"""Tests for buybacks_vs_dividends: sourced totals, growth, counterfactual."""
import statistics
import unittest

from buybacks_vs_dividends import (
    ERAS, PAYOUT, build_counterfactual, build_cumulative,
    build_drawdown_summary, build_drawdowns, build_episodes, build_eras,
    build_growth, build_incremental, build_incremental_summary,
    build_responsiveness, build_retention,
    build_retention_eras, build_rolling, build_rolling_volatility,
    build_rows, public_rows,
)


class TestRows(unittest.TestCase):
    def setUp(self):
        self.rows = build_rows()

    def test_ten_years(self):
        self.assertEqual([r["year"] for r in self.rows],
                         list(range(2015, 2025)))

    def test_shares_sum_to_100(self):
        for r in self.rows:
            self.assertAlmostEqual(
                r["buyback_share_pct"] + r["dividend_share_pct"], 100.0,
                places=0)

    def test_decade_totals_match_readme(self):
        total_buy = sum(r["buybacks_$B"] for r in self.rows)
        total_div = sum(r["dividends_$B"] for r in self.rows)
        self.assertAlmostEqual(total_buy, 7224.96, places=1)
        self.assertAlmostEqual(total_buy / (total_buy + total_div) * 100,
                               59.5, places=1)

    def test_public_rows_hide_helper(self):
        for r in public_rows(self.rows):
            self.assertNotIn("_op_earnings_$B", r)


class TestGrowth(unittest.TestCase):
    def setUp(self):
        self.rows = build_rows()
        self.growth = build_growth(self.rows)
        self.by_year = {g["year"]: g for g in self.growth}

    def test_nine_growth_years(self):
        self.assertEqual(len(self.growth), 9)
        self.assertEqual(self.growth[0]["year"], 2016)

    def test_2018_and_2020_episodes(self):
        self.assertAlmostEqual(self.by_year[2018]["buyback_growth_pct"],
                               55.3, places=0)
        self.assertAlmostEqual(self.by_year[2020]["buyback_growth_pct"],
                               -28.7, places=0)
        self.assertAlmostEqual(self.by_year[2020]["dividend_growth_pct"],
                               -0.5, places=0)

    def test_volatility_gap(self):
        div = [(self.rows[i]["dividends_$B"] / self.rows[i - 1]["dividends_$B"] - 1) * 100
               for i in range(1, len(self.rows))]
        buy = [(self.rows[i]["buybacks_$B"] / self.rows[i - 1]["buybacks_$B"] - 1) * 100
               for i in range(1, len(self.rows))]
        self.assertAlmostEqual(statistics.stdev(buy), 32.8, places=0)
        self.assertAlmostEqual(statistics.stdev(div), 3.1, places=0)


class TestCounterfactual(unittest.TestCase):
    def setUp(self):
        self.rows = build_rows()
        self.cf = build_counterfactual(self.rows)
        self.by_year = {c["year"]: c for c in self.cf}

    def test_anchor_year_has_zero_excess(self):
        self.assertEqual(self.cf[0]["annual_excess_$B"], 0.0)
        self.assertEqual(self.cf[0]["counterfactual_buybacks_$B"], 572.16)

    def test_2016_hand_math(self):
        # 572.16 grown at 2016 dividend growth (397.21 / 382.32).
        expected = 572.16 * 397.21 / 382.32
        self.assertAlmostEqual(
            self.by_year[2016]["counterfactual_buybacks_$B"], expected,
            places=1)

    def test_endpoint_converges(self):
        # Same CAGR for both channels, so the smooth path lands on the
        # actual 2024 level within a dollar.
        self.assertAlmostEqual(
            self.by_year[2024]["counterfactual_buybacks_$B"], 942.26,
            places=1)
        self.assertLess(abs(self.by_year[2024]["annual_excess_$B"]), 1.0)

    def test_cumulative_is_running_sum(self):
        run = 0.0
        for c in self.cf:
            run += c["annual_excess_$B"]
            self.assertAlmostEqual(c["cumulative_excess_$B"], run, places=1)

    def test_decade_timing_not_total(self):
        total_cf = sum(c["counterfactual_buybacks_$B"] for c in self.cf)
        total_actual = sum(r["buybacks_$B"] for r in self.rows)
        # Smooth path pays slightly MORE over the decade, not less.
        self.assertAlmostEqual(total_actual - total_cf, -134.9, places=0)
        worst = min(self.cf, key=lambda c: c["cumulative_excess_$B"])
        self.assertEqual(worst["year"], 2020)
        self.assertAlmostEqual(worst["cumulative_excess_$B"], -244.5,
                               places=0)


class TestResponsiveness(unittest.TestCase):
    def setUp(self):
        self.resp = build_responsiveness(build_rows())
        self.by_channel = {r["channel"]: r for r in self.resp}

    def test_three_channels_in_order(self):
        self.assertEqual([r["channel"] for r in self.resp],
                         ["dividends", "buybacks", "total_payout"])

    def test_up_down_year_counts(self):
        # Earnings rose in 7 growth years and fell in 2 (2020, 2022).
        for r in self.resp:
            self.assertEqual(r["earnings_up_years"], 7)
            self.assertEqual(r["earnings_down_years"], 2)

    def test_buybacks_track_earnings_dividends_do_not(self):
        buy = self.by_channel["buybacks"]
        div = self.by_channel["dividends"]
        self.assertAlmostEqual(
            buy["correlation_with_earnings_growth"], 0.84, places=1)
        self.assertAlmostEqual(buy["beta_to_earnings_growth"], 1.06,
                               places=1)
        self.assertAlmostEqual(
            div["correlation_with_earnings_growth"], 0.26, places=1)
        self.assertAlmostEqual(div["beta_to_earnings_growth"], 0.03,
                               places=1)
        self.assertGreater(buy["beta_to_earnings_growth"],
                           10 * div["beta_to_earnings_growth"])

    def test_total_payout_sits_between_channels(self):
        total = self.by_channel["total_payout"]
        self.assertAlmostEqual(total["beta_to_earnings_growth"], 0.59,
                               places=1)
        self.assertGreater(total["beta_to_earnings_growth"],
                           self.by_channel["dividends"]
                           ["beta_to_earnings_growth"])
        self.assertLess(total["beta_to_earnings_growth"],
                        self.by_channel["buybacks"]
                        ["beta_to_earnings_growth"])

    def test_up_down_split(self):
        buy = self.by_channel["buybacks"]
        div = self.by_channel["dividends"]
        # Buybacks were cut on average when earnings fell; dividends
        # still grew (2020 -0.5% and 2022 +10.4% average to +5.0%).
        self.assertAlmostEqual(buy["avg_growth_earnings_up_pct"], 15.8,
                               places=0)
        self.assertAlmostEqual(buy["avg_growth_earnings_down_pct"], -12.0,
                               places=0)
        self.assertAlmostEqual(div["avg_growth_earnings_down_pct"], 5.0,
                               places=0)

    def test_synthetic_proportional_channel(self):
        # Buyback growth is exactly 2x earnings growth each year
        # (+20/-20/+20 vs +10/-10/+10), dividends exactly 1x: beta and
        # correlation must come back 2.0/1.0 and 1.0/1.0.
        rows = build_rows([
            (2000, 100.0, 100.0, 100.0),
            (2001, 110.0, 120.0, 110.0),
            (2002, 99.0, 96.0, 99.0),
            (2003, 108.9, 115.2, 108.9),
        ])
        by_channel = {r["channel"]: r for r in build_responsiveness(rows)}
        self.assertAlmostEqual(
            by_channel["buybacks"]["beta_to_earnings_growth"], 2.0,
            places=2)
        self.assertAlmostEqual(
            by_channel["buybacks"]["correlation_with_earnings_growth"],
            1.0, places=2)
        self.assertAlmostEqual(
            by_channel["dividends"]["beta_to_earnings_growth"], 1.0,
            places=2)

    def test_constant_channel_has_no_beta(self):
        # A channel that never grows has zero variance: beta/corr are
        # None, never a crash or a fake 0.
        rows = build_rows([
            (2000, 100.0, 100.0, 100.0),
            (2001, 100.0, 120.0, 110.0),
            (2002, 100.0, 96.0, 99.0),
        ])
        by_channel = {r["channel"]: r for r in build_responsiveness(rows)}
        self.assertIsNone(
            by_channel["dividends"]["beta_to_earnings_growth"])
        self.assertIsNone(
            by_channel["dividends"]["correlation_with_earnings_growth"])


class TestCumulativeEras(unittest.TestCase):
    def setUp(self):
        self.rows = build_rows()
        self.cum = build_cumulative(self.rows)
        self.eras = build_eras(self.rows)
        self.by_era = {e["era"]: e for e in self.eras}

    def test_cumulative_first_year_equals_annual(self):
        # Cumulation starts at the 2015 annual row itself, so the first
        # cumulative payout ratio is the 2015 annual ratio (107.8%).
        first = self.cum[0]
        self.assertEqual(first["cumulative_total_payout_$B"], 954.48)
        self.assertAlmostEqual(first["cumulative_payout_ratio_pct"],
                               107.8, places=0)

    def test_cumulative_is_running_sum(self):
        run_payout = run_earn = 0.0
        for c, r in zip(self.cum, self.rows):
            run_payout += r["total_payout_$B"]
            run_earn += r["_op_earnings_$B"]
            self.assertAlmostEqual(c["cumulative_total_payout_$B"],
                                   run_payout, places=1)
            self.assertAlmostEqual(
                c["cumulative_operating_earnings_$B"], run_earn, places=1)

    def test_cumulative_endpoint_matches_decade_totals(self):
        last = self.cum[-1]
        self.assertAlmostEqual(last["cumulative_total_payout_$B"],
                               12142.88, places=1)
        self.assertAlmostEqual(
            last["cumulative_operating_earnings_$B"], 13649.99, places=1)
        # The decade paid out 89.0% of what it earned, even though the
        # first year alone paid out 107.8%.
        self.assertAlmostEqual(last["cumulative_payout_ratio_pct"],
                               89.0, places=0)
        self.assertAlmostEqual(last["cumulative_buyback_share_pct"],
                               59.5, places=0)

    def test_era_rows_cover_decade_exactly_once(self):
        parts = [e for e in self.eras if e["era"] != ERAS[-1][0]]
        self.assertEqual(sum(e["years"] for e in parts), 10)
        full = self.by_era[ERAS[-1][0]]
        self.assertAlmostEqual(
            sum(e["total_payout_$B"] for e in parts),
            full["total_payout_$B"], places=1)
        self.assertAlmostEqual(
            sum(e["buybacks_$B"] for e in parts),
            full["buybacks_$B"], places=1)

    def test_era_buyback_share_is_stable(self):
        # The v4 headline: pooled by era the mix barely moves, even
        # though the annual share ranges 51.8% to 63.9%.
        shares = [self.by_era[name]["buyback_share_pct"]
                  for name, _, _ in ERAS[:3]]
        self.assertAlmostEqual(shares[0], 59.6, places=0)
        self.assertAlmostEqual(shares[1], 59.9, places=0)
        self.assertAlmostEqual(shares[2], 58.8, places=0)
        self.assertLess(max(shares) - min(shares), 2.0)
        annual = [r["buyback_share_pct"] for r in self.rows]
        self.assertGreater(max(annual) - min(annual), 10.0)

    def test_era_payout_ratio_falls(self):
        ratios = [self.by_era[name]["payout_ratio_op_earnings_pct"]
                  for name, _, _ in ERAS[:3]]
        self.assertAlmostEqual(ratios[0], 97.2, places=0)
        self.assertAlmostEqual(ratios[1], 87.5, places=0)
        self.assertAlmostEqual(ratios[2], 78.7, places=0)
        self.assertEqual(ratios, sorted(ratios, reverse=True))

    def test_era_hand_math_pre_pandemic(self):
        # 2015-2019 pooled by hand from PAYOUT.
        sel = [p for p in PAYOUT if 2015 <= p[0] <= 2019]
        div = sum(p[1] for p in sel)
        buy = sum(p[2] for p in sel)
        earn = sum(p[3] for p in sel)
        era = self.by_era[ERAS[0][0]]
        self.assertAlmostEqual(era["dividends_$B"], div, places=1)
        self.assertAlmostEqual(era["buybacks_$B"], buy, places=1)
        self.assertAlmostEqual(era["payout_ratio_op_earnings_pct"],
                               (div + buy) / earn * 100, places=0)
        self.assertAlmostEqual(era["avg_annual_payout_$B"],
                               (div + buy) / 5, places=1)


class TestRetention(unittest.TestCase):
    def setUp(self):
        self.rows = build_rows()
        self.ret = build_retention(self.rows)
        self.by_year = {r["year"]: r for r in self.ret}
        self.eras = build_retention_eras(self.rows)
        self.by_era = {e["era"]: e for e in self.eras}

    def test_retention_ratio_complements_payout_ratio(self):
        for ret, row in zip(self.ret, self.rows):
            self.assertAlmostEqual(
                ret["retention_ratio_pct"]
                + row["payout_ratio_op_earnings_pct"], 100.0, places=0)
            self.assertAlmostEqual(
                ret["retained_$B"],
                row["_op_earnings_$B"] - row["total_payout_$B"], places=1)

    def test_only_2015_2016_overpaid(self):
        over = [r["year"] for r in self.ret if r["over_payout"] == "yes"]
        self.assertEqual(over, [2015, 2016])
        self.assertAlmostEqual(self.by_year[2015]["retained_$B"],
                               -69.10, places=1)
        self.assertAlmostEqual(self.by_year[2015]["retention_ratio_pct"],
                               -7.8, places=0)

    def test_cumulative_trough_and_turn(self):
        trough = min(self.ret, key=lambda r: r["cumulative_retained_$B"])
        self.assertEqual(trough["year"], 2016)
        self.assertAlmostEqual(trough["cumulative_retained_$B"],
                               -82.84, places=1)
        # The balance first turns positive at end-2017 and never
        # goes negative again.
        self.assertAlmostEqual(self.by_year[2017]["cumulative_retained_$B"],
                               43.99, places=1)
        for r in self.ret:
            if r["year"] >= 2017:
                self.assertGreater(r["cumulative_retained_$B"], 0)

    def test_decade_retained(self):
        self.assertAlmostEqual(self.ret[-1]["cumulative_retained_$B"],
                               1507.11, places=1)
        full = self.by_era[ERAS[-1][0]]
        self.assertAlmostEqual(full["retained_$B"], 1507.11, places=1)
        self.assertAlmostEqual(full["retention_ratio_pct"], 11.0,
                               places=0)
        self.assertEqual(full["over_payout_years"], 2)

    def test_era_retention_rises_monotonically(self):
        ratios = [self.by_era[name]["retention_ratio_pct"]
                  for name, _, _ in ERAS[:3]]
        self.assertAlmostEqual(ratios[0], 2.8, places=0)
        self.assertAlmostEqual(ratios[1], 12.5, places=0)
        self.assertAlmostEqual(ratios[2], 21.3, places=0)
        self.assertEqual(ratios, sorted(ratios))
        parts = [e for e in self.eras if e["era"] != ERAS[-1][0]]
        self.assertAlmostEqual(
            sum(e["retained_$B"] for e in parts),
            self.by_era[ERAS[-1][0]]["retained_$B"], places=1)

    def test_dividends_alone_never_overpay(self):
        # The attribution check: in every year dividends alone were
        # well under earnings, so over-payout needs the buyback leg.
        for r in self.rows:
            self.assertLess(r["dividends_vs_op_pct"], 50.0)
        self.assertAlmostEqual(
            max(r["dividends_vs_op_pct"] for r in self.rows), 47.4,
            places=0)

    def test_synthetic_hand_math(self):
        rows = build_rows([
            (2000, 40.0, 70.0, 100.0),
            (2001, 40.0, 40.0, 100.0),
        ])
        ret = build_retention(rows)
        self.assertAlmostEqual(ret[0]["retained_$B"], -10.0, places=1)
        self.assertEqual(ret[0]["over_payout"], "yes")
        self.assertAlmostEqual(ret[1]["retained_$B"], 20.0, places=1)
        self.assertAlmostEqual(ret[1]["cumulative_retained_$B"], 10.0,
                               places=1)
        self.assertEqual(ret[1]["over_payout"], "no")


class TestDrawdowns(unittest.TestCase):
    def setUp(self):
        self.rows = build_rows()
        self.dd = build_drawdowns(self.rows)
        self.by_year = {d["year"]: d for d in self.dd}
        self.eps = build_episodes(self.rows)
        self.summary = {s["channel"]: s
                        for s in build_drawdown_summary(self.rows)}

    def test_peak_years_are_zero(self):
        # 2015 is the first year, so every channel starts at its peak.
        for col in ("dividends_drawdown_pct", "buybacks_drawdown_pct",
                    "total_payout_drawdown_pct",
                    "operating_earnings_drawdown_pct"):
            self.assertEqual(self.dd[0][col], 0.0)
        # Dividends set a new peak in every year except 2020.
        for d in self.dd:
            if d["year"] != 2020:
                self.assertEqual(d["dividends_drawdown_pct"], 0.0)

    def test_2020_depths(self):
        y2020 = self.by_year[2020]
        self.assertAlmostEqual(y2020["buybacks_drawdown_pct"], -35.5,
                               places=0)
        self.assertAlmostEqual(
            y2020["operating_earnings_drawdown_pct"], -21.9, places=0)
        self.assertAlmostEqual(y2020["total_payout_drawdown_pct"],
                               -20.6, places=0)
        self.assertAlmostEqual(y2020["dividends_drawdown_pct"], -0.5,
                               places=0)
        # The buyback drawdown was deeper than the earnings drawdown
        # it was responding to.
        self.assertLess(y2020["buybacks_drawdown_pct"],
                        y2020["operating_earnings_drawdown_pct"])

    def test_buybacks_three_episodes_dividends_one(self):
        buy = [e for e in self.eps if e["channel"] == "buybacks"]
        div = [e for e in self.eps if e["channel"] == "dividends"]
        self.assertEqual(len(buy), 3)
        self.assertEqual(len(div), 1)
        self.assertEqual(self.summary["buybacks"]["episodes"], 3)
        self.assertEqual(self.summary["buybacks"]["years_below_peak"], 5)
        self.assertEqual(self.summary["dividends"]["years_below_peak"], 1)

    def test_deepest_episode_hand_math(self):
        deepest = min((e for e in self.eps if e["channel"] == "buybacks"),
                      key=lambda e: e["max_drawdown_pct"])
        self.assertEqual(deepest["peak_year"], 2018)
        self.assertAlmostEqual(deepest["peak_value_$B"], 806.41, places=1)
        self.assertEqual(deepest["trough_year"], 2020)
        self.assertAlmostEqual(deepest["trough_value_$B"], 519.76,
                               places=1)
        self.assertAlmostEqual(deepest["max_drawdown_pct"],
                               (519.76 / 806.41 - 1) * 100, places=0)
        self.assertEqual(deepest["recovery_year"], 2021)
        self.assertEqual(deepest["years_to_recovery"], 3)
        self.assertEqual(deepest["years_below_peak"], 2)

    def test_all_episodes_recovered(self):
        # Every episode in this sample closes: the last year, 2024,
        # is a fresh peak for dividends, buybacks, and total payout.
        for e in self.eps:
            self.assertIsNotNone(e["recovery_year"])
            self.assertEqual(
                e["years_to_recovery"],
                e["recovery_year"] - e["peak_year"])

    def test_summary_matches_drawdown_rows(self):
        for name, s in self.summary.items():
            col = [d[f"{name}_drawdown_pct"] for d in self.dd]
            self.assertAlmostEqual(s["max_drawdown_pct"], min(col),
                                   places=1)
            self.assertEqual(s["years_below_peak"],
                             sum(1 for c in col if c < 0))
            self.assertEqual(s["worst_trough_year"],
                             self.dd[col.index(min(col))]["year"])

    def test_synthetic_unrecovered_episode(self):
        rows = build_rows([
            (2000, 100.0, 100.0, 100.0),
            (2001, 110.0, 80.0, 110.0),
            (2002, 120.0, 90.0, 120.0),
        ])
        buy = [e for e in build_episodes(rows)
               if e["channel"] == "buybacks"]
        self.assertEqual(len(buy), 1)
        self.assertAlmostEqual(buy[0]["max_drawdown_pct"], -20.0,
                               places=1)
        self.assertIsNone(buy[0]["recovery_year"])
        self.assertIsNone(buy[0]["years_to_recovery"])
        dd = build_drawdowns(rows)
        self.assertAlmostEqual(dd[2]["buybacks_drawdown_pct"], -10.0,
                               places=1)


class TestRolling(unittest.TestCase):
    def setUp(self):
        self.rows = build_rows()
        self.rolling = build_rolling(self.rows)
        self.by_end = {r["end_year"]: r for r in self.rolling}

    def test_window_count_and_labels(self):
        # 10 years, 3-year trailing windows: 8 windows, 2015-2017 first.
        self.assertEqual(len(self.rolling), 8)
        self.assertEqual(self.rolling[0]["window"], "2015-2017")
        self.assertEqual(self.rolling[-1]["window"], "2022-2024")
        self.assertTrue(all(r["years"] == 3 for r in self.rolling))
        self.assertEqual([r["end_year"] for r in self.rolling],
                         list(range(2017, 2025)))

    def test_first_window_hand_math(self):
        w = self.by_end[2017]
        div = 382.32 + 397.21 + 419.77
        buy = 572.16 + 536.38 + 519.40
        earn = 885.38 + 919.85 + 1066.00
        self.assertAlmostEqual(w["dividends_$B"], div, places=1)
        self.assertAlmostEqual(w["buybacks_$B"], buy, places=1)
        self.assertAlmostEqual(w["buyback_share_pct"],
                               buy / (div + buy) * 100, places=0)
        self.assertAlmostEqual(w["payout_ratio_op_earnings_pct"],
                               (div + buy) / earn * 100, places=0)

    def test_retention_complements_payout_ratio(self):
        for r in self.rolling:
            self.assertAlmostEqual(
                r["retention_ratio_pct"]
                + r["payout_ratio_op_earnings_pct"], 100.0, places=1)

    def test_share_band_narrower_than_annual(self):
        roll = [r["buyback_share_pct"] for r in self.rolling]
        annual = [r["buyback_share_pct"] for r in self.rows]
        self.assertLess(max(roll) - min(roll), max(annual) - min(annual))

    def test_last_window_matches_manual_totals(self):
        w = self.by_end[2024]
        sel = [r for r in self.rows if 2022 <= r["year"] <= 2024]
        self.assertAlmostEqual(
            w["total_payout_$B"],
            sum(r["total_payout_$B"] for r in sel), places=1)
        self.assertAlmostEqual(
            w["avg_annual_payout_$B"], w["total_payout_$B"] / 3, places=1)

    def test_window_parameter(self):
        five = build_rolling(self.rows, window=5)
        self.assertEqual(len(five), 6)
        self.assertEqual(five[0]["window"], "2015-2019")
        # The 5-year first window pools the same years as era 1.
        era = {e["era"]: e for e in build_eras(self.rows)}
        self.assertAlmostEqual(
            five[0]["buyback_share_pct"],
            era["2015-2019_pre_pandemic"]["buyback_share_pct"], places=1)

    def test_synthetic_flat_series(self):
        rows = build_rows([(2000 + i, 100.0, 100.0, 400.0)
                           for i in range(4)])
        roll = build_rolling(rows)
        self.assertEqual(len(roll), 2)
        for r in roll:
            self.assertAlmostEqual(r["buyback_share_pct"], 50.0, places=1)
            self.assertAlmostEqual(r["payout_ratio_op_earnings_pct"],
                                   50.0, places=1)
            self.assertAlmostEqual(r["retention_ratio_pct"], 50.0,
                                   places=1)


class TestIncremental(unittest.TestCase):
    def setUp(self):
        self.rows = build_rows()
        self.inc = build_incremental(self.rows)
        self.by_year = {r["year"]: r for r in self.inc}
        self.summary = {s["group"]: s
                        for s in build_incremental_summary(self.rows)}

    def test_nine_change_years_starting_2016(self):
        self.assertEqual(len(self.inc), 9)
        self.assertEqual([r["year"] for r in self.inc],
                         list(range(2016, 2025)))
        self.assertEqual(
            [r["earnings_direction"] for r in self.inc].count("down"), 2)

    def test_deltas_telescope_to_endpoint_change(self):
        # Summing the annual deltas must land exactly on the 2024
        # minus 2015 level change for every series.
        for col, key in (("delta_dividends_$B", "dividends_$B"),
                         ("delta_buybacks_$B", "buybacks_$B"),
                         ("delta_total_payout_$B", "total_payout_$B"),
                         ("delta_operating_earnings_$B",
                          "_op_earnings_$B")):
            self.assertAlmostEqual(
                sum(r[col] for r in self.inc),
                self.rows[-1][key] - self.rows[0][key], places=1)
        self.assertAlmostEqual(
            sum(r["delta_total_payout_$B"] for r in self.inc), 617.69,
            places=1)
        self.assertAlmostEqual(
            sum(r["delta_operating_earnings_$B"] for r in self.inc),
            1081.15, places=1)

    def test_2018_hand_math(self):
        y = self.by_year[2018]
        self.assertAlmostEqual(y["delta_buybacks_$B"],
                               806.41 - 519.40, places=1)
        self.assertAlmostEqual(y["delta_total_payout_$B"], 323.55,
                               places=1)
        # Payout rose half again as much as earnings did that year.
        self.assertAlmostEqual(y["incremental_payout_ratio_pct"], 150.0,
                               places=0)
        self.assertAlmostEqual(
            y["buyback_share_of_incremental_payout_pct"], 88.7, places=0)

    def test_2020_down_year(self):
        y = self.by_year[2020]
        self.assertEqual(y["earnings_direction"], "down")
        self.assertAlmostEqual(y["delta_buybacks_$B"], -208.98, places=1)
        self.assertAlmostEqual(y["delta_dividends_$B"], -2.30, places=1)
        self.assertAlmostEqual(y["incremental_payout_ratio_pct"], 73.9,
                               places=0)
        self.assertAlmostEqual(
            y["buyback_share_of_incremental_payout_pct"], 98.9, places=0)

    def test_summary_pooled_ratios(self):
        up = self.summary["earnings_up_years"]
        dn = self.summary["earnings_down_years"]
        all_ = self.summary["all_years"]
        self.assertEqual((up["years"], dn["years"], all_["years"]),
                         (7, 2, 9))
        self.assertAlmostEqual(up["incremental_payout_ratio_pct"], 49.9,
                               places=0)
        self.assertAlmostEqual(
            up["buyback_share_of_incremental_payout_pct"], 73.3,
            places=0)
        self.assertAlmostEqual(dn["incremental_payout_ratio_pct"], 29.9,
                               places=0)
        self.assertAlmostEqual(all_["incremental_payout_ratio_pct"],
                               57.1, places=0)
        # Over the full span the incremental buyback share lands on
        # the level share (about 60%), even though the up/down splits
        # sit far from it.
        self.assertAlmostEqual(
            all_["buyback_share_of_incremental_payout_pct"], 60.0,
            places=0)

    def test_down_years_dividends_rose_buybacks_absorbed_cut(self):
        dn = self.summary["earnings_down_years"]
        self.assertAlmostEqual(dn["delta_dividends_$B"], 51.04, places=1)
        self.assertAlmostEqual(dn["delta_buybacks_$B"], -168.02,
                               places=1)
        # Buybacks absorbed more than the whole net cut.
        self.assertAlmostEqual(
            dn["buyback_share_of_incremental_payout_pct"], 143.6,
            places=0)
        self.assertGreater(
            dn["buyback_share_of_incremental_payout_pct"], 100.0)

    def test_synthetic_zero_changes_give_none(self):
        rows = build_rows([
            (2000, 100.0, 100.0, 500.0),
            (2001, 100.0, 100.0, 500.0),
            (2002, 110.0, 130.0, 500.0),
        ])
        inc = build_incremental(rows)
        # No change at all in 2001: both ratios are undefined.
        self.assertIsNone(inc[0]["incremental_payout_ratio_pct"])
        self.assertIsNone(
            inc[0]["buyback_share_of_incremental_payout_pct"])
        # Earnings flat in 2002 while payout rose: ratio None, but
        # the buyback share of the +40 payout change is 75%.
        self.assertIsNone(inc[1]["incremental_payout_ratio_pct"])
        self.assertAlmostEqual(
            inc[1]["buyback_share_of_incremental_payout_pct"], 75.0,
            places=1)


class TestRollingVolatility(unittest.TestCase):
    def setUp(self):
        self.rows = build_rows()
        self.rv = build_rolling_volatility(self.rows)
        self.by_window = {r["window"]: r for r in self.rv}

    def test_seven_windows(self):
        # 9 growth years, trailing 3-growth-year windows: 7 windows,
        # the first covering growth years 2016-2018.
        self.assertEqual(len(self.rv), 7)
        self.assertEqual(self.rv[0]["window"], "2016-2018")
        self.assertEqual(self.rv[0]["end_year"], 2018)
        self.assertEqual(self.rv[-1]["window"], "2022-2024")
        for r in self.rv:
            self.assertEqual(r["growth_years"], 3)

    def test_first_window_hand_math(self):
        # Buyback growth 2016-2018: -6.25%, -3.17%, +55.26% (unrounded
        # from the sourced levels); sample stdev is 34.7 pts.
        g = [(self.rows[i]["buybacks_$B"] / self.rows[i - 1]["buybacks_$B"]
              - 1) * 100 for i in range(1, 4)]
        self.assertAlmostEqual(
            self.by_window["2016-2018"]["buybacks_growth_volatility_pts"],
            statistics.stdev(g), places=1)
        self.assertAlmostEqual(
            self.by_window["2016-2018"]["buybacks_growth_volatility_pts"],
            34.7, places=0)

    def test_peak_window_holds_cut_and_rebound(self):
        # The 2019-2021 window holds both the 2020 buyback cut and the
        # 2021 rebound, so it is the peak-volatility window.
        peak = max(self.rv, key=lambda r: r["buybacks_growth_volatility_pts"])
        self.assertEqual(peak["window"], "2019-2021")
        self.assertAlmostEqual(peak["buybacks_growth_volatility_pts"],
                               52.1, places=0)

    def test_last_window_is_calmest_for_buybacks(self):
        calmest = min(self.rv,
                      key=lambda r: r["buybacks_growth_volatility_pts"])
        self.assertEqual(calmest["window"], "2022-2024")
        self.assertAlmostEqual(calmest["buybacks_growth_volatility_pts"],
                               16.2, places=0)

    def test_dividend_volatility_always_small(self):
        for r in self.rv:
            self.assertGreaterEqual(r["dividends_growth_volatility_pts"],
                                    1.6)
            self.assertLessEqual(r["dividends_growth_volatility_pts"], 5.5)
            self.assertLess(r["dividends_growth_volatility_pts"],
                            r["buybacks_growth_volatility_pts"])

    def test_ratio_never_closes(self):
        ratios = [r["buyback_to_dividend_volatility_ratio"] for r in self.rv]
        self.assertAlmostEqual(min(ratios), 5.2, places=1)
        self.assertAlmostEqual(max(ratios), 22.3, places=1)
        for r in self.rv:
            self.assertAlmostEqual(
                r["buyback_minus_dividend_volatility_pts"],
                r["buybacks_growth_volatility_pts"]
                - r["dividends_growth_volatility_pts"], places=1)

    def test_full_span_matches_v1_volatility(self):
        # A window spanning all 9 growth years reproduces the v1
        # whole-decade figures: buybacks 32.8 pts, dividends 3.1.
        full = build_rolling_volatility(self.rows, window=9)
        self.assertEqual(len(full), 1)
        self.assertEqual(full[0]["window"], "2016-2024")
        self.assertAlmostEqual(full[0]["buybacks_growth_volatility_pts"],
                               32.8, places=0)
        self.assertAlmostEqual(full[0]["dividends_growth_volatility_pts"],
                               3.1, places=0)


if __name__ == "__main__":
    unittest.main()
