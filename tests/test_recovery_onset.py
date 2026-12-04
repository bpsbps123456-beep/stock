import unittest

import pandas as pd

from data.derived.analysis.recovery_onset_20261204 import study


class RecoveryOnsetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prices = pd.read_csv(study.HERE / 'prices.csv').set_index(['symbol', 'date'])
        cls.ledger = pd.read_csv(study.HERE / 'signals.csv')

    def test_price_target_starts_at_next_open_and_expires_at_window_end(self):
        targets = study.future_outcomes(self.prices)
        for symbol in study.SYMBOLS:
            prices = self.prices.loc[symbol]
            for i, date in enumerate(prices.index):
                next_three = prices.iloc[i + 1:i + 4]
                hit = targets.at[date, symbol + '_hit']
                if len(next_three) < 3:
                    self.assertTrue(pd.isna(hit))
                    self.assertTrue(pd.isna(targets.at[date, symbol + '_r3']))
                    continue
                entry = next_three.open.iloc[0]
                good = next_three.close > entry
                self.assertEqual(hit, bool(good.iloc[-1] and sum(good) >= 2))
                self.assertAlmostEqual(targets.at[date, symbol + '_r3'], 100 * (next_three.close.iloc[-1] / entry - 1))
        expected_weak = [False] * len(targets)
        closes = self.prices.loc['QQQ'].close.tolist()
        for i in range(6, len(closes)):
            expected_weak[i] = any(closes[j - 1] < closes[j - 6] for j in range(max(6, i - 2), i + 1))
        self.assertEqual(targets.prior_weak.tolist(), expected_weak)

    def test_repeats_need_distinct_days_and_independent_alerts_keep_cooldown(self):
        for (_, _, rule), group in self.ledger.groupby(['mode', 'scope', 'rule']):
            group = group.sort_values('date').reset_index(drop=True)
            raw = group.raw.notna() & group.available
            repeated = raw.shift(1, fill_value=False) | raw.shift(2, fill_value=False)
            flags = raw & group.opportunity
            if rule.endswith('2'):
                flags &= repeated
            self.assertEqual(group.signal.tolist(), flags.tolist())
            last = -4
            for i, flag in enumerate(flags):
                selected = flag and i - last > 3
                self.assertEqual(group.independent.iat[i], selected)
                if selected:
                    last = i
                if flag and rule.endswith('2'):
                    prev = i - (1 if raw.iat[i - 1] else 2)
                    self.assertEqual(group.first_date.iat[i], group.date.iat[prev])

    def test_trough_detection_excludes_marks_before_trough_close(self):
        ledger = self.ledger.copy()
        ledger['at'] = pd.to_datetime(ledger['at'], utc=True)
        found = study.turns(self.prices, ledger)
        detected = found[found.detected]
        self.assertGreater(len(detected), 0)
        for row in detected.itertuples():
            self.assertGreaterEqual(row.at, study.CAL.session_close(row.trough))
            self.assertIn(row.sessions, (0, 1, 2))
        prices = self.prices.loc['QQQ']
        for date in found.trough.unique():
            i = prices.index.get_loc(date)
            self.assertLess(prices.close.iat[i], prices.close.iloc[i-5:i].min())
            path = prices.close.iloc[i+1:i+4] > prices.close.iat[i]
            self.assertTrue(path.iloc[-1] and sum(path) >= 2)

    def test_one_bar_comparison_preserves_the_two_bar_rule_and_dip(self):
        check = pd.read_csv(study.HERE / 'bar_count.csv').set_index('date')
        original = self.ledger.query("mode == 'pre' and scope == 'QQQ' and rule == 'half1'").set_index('date')
        self.assertTrue(check.two_independent.equals(original.independent))
        self.assertTrue(check.two.equals(original['at']))
        first = check[check.one.notna()]
        self.assertTrue(first.opportunity.all())
        self.assertTrue(first.minutes_one.ge(5).all())
        self.assertTrue(check.loc[check.two.notna(), 'minutes_saved'].ge(5).all())
