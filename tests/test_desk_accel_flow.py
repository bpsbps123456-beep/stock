"""개장 23분 보조 지표의 연구 대조·시점·결측·만료 시험. 네트워크와 실제 기록은 쓰지 않는다."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from desk import accel_early as ae, accel_flow as flow, flow23_job, ops, semi_accel as sa
from gbrc import manifest


def et(clock, day="2026-12-28"):
    return pd.Timestamp(f"{day} {clock}", tz=sa.NY)


def record(t="2026-12-24", e="2026-12-28", end="2026-12-29"):
    return dict(decision_date=t, entry_date=e, exit_date=end, locked_at=sa._kst(et("08:00", e)),
                picks=[dict(rank=i, ticker=s, s2=.1 / i) for i, s in enumerate("ABC", 1)])


def minute(start, i, price):
    return dict(t=sa._utc(start + i * flow.MIN), o=price, c=price, v=10)


class StudyTests(unittest.TestCase):
    def test_all_forecasts_and_missing_decisions(self):
        manifest.verify(flow.SOURCE / "flow23/inputs_manifest.json")
        ref = pd.read_csv(flow.SOURCE / "model_trades.csv")
        a = flow.history()
        days = a.loc[a.e.isin(ref.e)].copy()
        self.assertEqual(len(days), 246)
        sip = []
        for _, g in days.groupby("e"):
            model = flow.train(a, g.t.iloc[0])
            sip.extend(model.predict(flow.features(g).to_numpy()))
        np.testing.assert_allclose(sip, ref.forecast, atol=5.1e-11, rtol=0)
        np.testing.assert_array_equal(np.array(sip) > 0, ref.early)
        stamp = "2026-12-22"
        g = days.loc[days.e == stamp]
        old = pd.read_csv(flow.SOURCE / "flow23/iex.csv").query("e == @stamp")
        start = sa._session_open(stamp)
        bars = {p.ticker: [minute(start, m, x) for m, x in ((14, p.iex15), (22, p.iex23)) if pd.notna(x)]
                for p in old.itertuples()}
        vals = flow.evaluate(flow.train(a, g.t.iloc[0]), g.to_dict("records"), bars, "iex")
        by_name = {p["ticker"]: p for p in vals}
        self.assertIn("issue", by_name["TMUS"])
        self.assertTrue(by_name["SHOP"]["early"])
        self.assertFalse(ref.loc[(ref.e == stamp) & (ref.ticker == "SHOP"), "early"].item())

    def test_future_labels_and_later_bars_cannot_change_prediction(self):
        a = flow.history().copy()
        d = "2026-12-09"
        first = flow.train(a, d)
        a.loc[a.exit > d, ["o24", "next", "c23"]] = 9.e6
        later = flow.train(a, d)
        np.testing.assert_array_equal(first.beta, later.beta)
        self.assertEqual(first.mean, later.mean)


class FlowTests(unittest.TestCase):
    def setUp(self):
        self.rec = record()
        self.events = []
        self.records = {"2026-12-24": self.rec, "2026-12-23": record("2026-12-23", "2026-12-24", "2026-12-28")}
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.enterContext(mock.patch.object(flow, "CACHE", Path(self.tmp.name)))
        self.enterContext(mock.patch.object(flow, "SEEN", Path(self.tmp.name) / "seen"))
        self.enterContext(mock.patch.object(ae, "LEDGER", Path(self.tmp.name) / "paper.jsonl"))
        self.enterContext(mock.patch.object(flow, "_LIVE", {}))
        self.enterContext(mock.patch.object(sa, "records", return_value=self.records))
        self.enterContext(mock.patch.object(sa, "_headers", return_value={}))
        self.enterContext(mock.patch.object(sa, "_fetch_window", side_effect=self.fetch))
        flow._ready.cache_clear()
        self.addCleanup(flow._ready.cache_clear)
        flow._fit_locked.cache_clear()
        self.addCleanup(flow._fit_locked.cache_clear)

    def fetch(self, names, start, end, headers, frame, adjustment, *, feed, quick):
        self.events.append((feed, frame, end))
        self.assertTrue(quick)
        self.assertEqual(adjustment, "split")
        day = start.tz_convert(sa.NY).date().isoformat()
        if frame == "1Day":
            dates = sa.sessions_ending(end.tz_convert(sa.NY).date().isoformat(), 23)
            return {s: [dict(t=sa._utc(et("00:00", d)), h=101+i, l=99+i, c=100+i, v=100+i)
                        for i, (d, _) in enumerate(dates)] for s in names}
        opened = sa._session_open(day)
        return {s: [minute(opened, i, 120 + i/100) for i in (-6, -5, 0, 4, 14, 22, 23, 24, 25)
                    if start <= opened + i * flow.MIN <= end] for s in names}

    def job_at(self, start):
        clock = [start]

        def advance(seconds):
            clock[0] += pd.Timedelta(seconds=seconds)

        with mock.patch.object(sa, "_clock", side_effect=lambda: clock[0]), \
                mock.patch.object(flow23_job, "time", sleep=advance):
            return flow23_job.collect()

    def test_job_without_browser_and_first_signal_shared_with_browser(self):
        result = self.job_at(et("09:49"))
        self.assertEqual(result["received"], [1, 2, 3])
        self.assertTrue(result["ok"])
        self.assertEqual([event[0] for event in self.events], ["sip", "sip", "iex"])
        path = flow.SEEN / self.rec["entry_date"] / "1.json"
        original = path.read_bytes()
        self.assertEqual(json.loads(original)["pick"]["received_kst"], sa._kst(et("09:53:02")))
        # 독립 프로세스에서 이미 잠근 점수를 읽어야 한다.
        flow._LIVE.clear()
        with mock.patch.object(sa, "_clock", return_value=et("09:53:20")):
            self.assertEqual(flow.payload()["picks"][0]["received_kst"], sa._kst(et("09:53:02")))
        self.assertEqual(len(self.events), 3)
        self.assertEqual(path.read_bytes(), original)

    def test_job_retries_only_until_expiry_and_preserves_first_missing(self):
        first = [dict(ticker=t, rank=i, issue="지연") for i, t in enumerate("ABC", 1)]
        second = [dict(ticker=t, rank=i, early=False, edge_pp=-.2) for i, t in enumerate("ABC", 1)]
        with mock.patch.object(flow, "_late", side_effect=[first, second]):
            result = self.job_at(et("09:53:03"))
        self.assertTrue(result["ok"])
        lock = flow._lock(self.rec)
        self.assertEqual(flow._missing(lock, 1)["received_kst"], sa._kst(et("09:53:03")))
        self.assertEqual(flow._observation(lock, 1)["received_kst"], sa._kst(et("09:53:07")))
        flow._LIVE.clear()
        with mock.patch.object(flow, "payload", return_value=dict(status="blocked", issue="지연")) as get:
            result = self.job_at(et("09:53:55"))
        self.assertFalse(result["ok"])
        self.assertEqual(get.call_count, 2)

    def test_job_skips_other_season_holiday_and_expired_without_replay(self):
        for stamp in (et("08:49"), et("10:49", "2026-10-30"), et("09:49", "2027-01-01"), et("09:54")):
            self.assertEqual(self.job_at(stamp)["status"], "outside")
        self.assertFalse(self.events)
        self.assertFalse(flow.SEEN.exists())
        self.assertEqual(flow23_job.main(["--replay"]), 2)
        with mock.patch.object(flow, "payload", return_value=dict(status="unlocked")):
            result = self.job_at(pd.Timestamp("2026-10-30 22:53:58", tz=sa.KST))
        self.assertEqual(result["status"], "unlocked")
        self.assertFalse(result["ok"])

    def test_separate_weekday_job(self):
        script = ops.install_script("python.exe", Path("desk's root"), flow23=True)
        for term in (ops.FLOW_TASK, "-B -m desk flow23", "-WakeToRun", "IgnoreNew", "desk''s root",
                     "-Weekly -DaysOfWeek Monday,Tuesday,Wednesday,Thursday,Friday", *ops.FLOW_TIMES):
            self.assertIn(term, script)
        self.assertNotIn(ops.TASK_NAME, script)

    def test_status_time_boundaries_live_uses_only_completed_bars(self):
        d = flow.payload(et("09:50:59"))
        self.assertEqual(d["status"], "waiting")
        self.assertEqual(d["signal"], "2026-12-28T23:53:00+09:00")
        self.assertEqual(d["confirm"], "2026-12-29T00:09:00+09:00")
        self.assertFalse(self.events)
        self.assertEqual(flow.payload(et("09:51"))["status"], "ready")
        self.assertEqual(flow.payload(et("09:52:59"))["status"], "ready")
        self.assertEqual(len(self.events), 2)
        self.assertEqual(self.events[-1], ("sip", "1Min", et("09:34")))
        self.assertEqual(flow.payload(et("09:53:01"))["status"], "ready")
        live = flow.payload(et("09:53:02"))
        self.assertEqual(live["status"], "live")
        self.assertEqual(live["training_days"], 123)
        self.assertEqual(len(live["picks"]), 3)
        self.assertEqual(self.events[-1], ("iex", "1Min", et("09:52")))
        self.assertEqual(flow.payload(et("09:53:40"))["picks"], live["picks"])
        self.assertEqual(len(self.events), 3)
        self.assertEqual(flow.payload(et("09:54"))["status"], "expired")
        self.assertNotIn("picks", flow.payload(et("09:54")))
        self.assertFalse(any(Path(self.tmp.name).iterdir()))
        json.dumps(live, allow_nan=False)

    def test_calendar_daylight_saving_and_late_or_missing_lock(self):
        self.records["2026-10-29"] = record("2026-10-29", "2026-10-30", "2026-11-02")
        d = flow.payload(et("09:40", "2026-10-30"))
        self.assertEqual(d["signal"], "2026-10-30T22:53:00+09:00")
        self.assertEqual(d["deadline"], "2026-10-30T22:54:00+09:00")
        self.rec["locked_at"] = sa._kst(et("09:30"))
        self.assertEqual(flow.payload(et("09:53"))["status"], "blocked")
        self.records.clear()
        self.assertEqual(flow.payload(et("09:53"))["status"], "unlocked")
        self.assertFalse(self.events)

    def test_confirmation_is_only_a_separate_replay(self):
        d = flow.payload(et("10:08:59"), replay=True)
        self.assertEqual((d["status"], d["entry"]), ("replay", "2026-12-24"))
        d = flow.payload(et("10:09"), replay=True)
        self.assertEqual((d["status"], d["entry"]), ("replay", "2026-12-28"))
        self.assertEqual(d["picks"], d["sip"])
        self.assertFalse(flow._LIVE)
        self.assertNotIn("picks", flow.payload(et("10:09")))

    def _sparse_iex(self, *args, **kwargs):
        bars = self.fetch(*args, **kwargs)
        if kwargs["feed"] == "iex":
            bars["A"] = bars["A"][:1]  # ASML 12/29, 23분만 빠짐
            bars["B"] = bars["B"][1:]  # CDNS 12/28·29, 15분만 빠짐
        return bars

    @staticmethod
    def _chart(ticker):
        times = [int(et(t).timestamp()) for t in ("09:44", "09:52", "09:53")]
        quote = dict(open=[121, 122, 999], close=[121, 122, 999], volume=[10, 15, 1])
        meta = dict(symbol=ticker, dataGranularity="1m", currency="USD")
        return dict(meta=meta, timestamp=times, indicators=dict(quote=[quote]))

    def test_live_only_fills_exact_gaps_and_preserves_both_first_records(self):
        def yahoo(url, **kwargs):
            ticker = url.split("/")[-1]
            self.assertEqual(kwargs["params"]["period2"], int(et("09:53").timestamp()))
            data = self._chart(ticker)
            if ticker == "B":
                data["indicators"]["quote"][0]["close"][1] = None
            return mock.Mock(**{"json.return_value": {"chart": {"result": [data]}}})

        with mock.patch.object(sa, "_fetch_window", side_effect=self._sparse_iex), \
                mock.patch.object(flow.requests, "get", side_effect=yahoo) as get, \
                mock.patch.object(sa, "_clock", return_value=et("09:53:03")):
            live = flow.payload()["picks"]
            a, b, c = live
            self.assertEqual([a["yahoo_minutes"], b["yahoo_minutes"]], [[23], [15]])
            self.assertEqual([p["prices"]["c15"] for p in live], [120.14, 121, 120.14])
            self.assertEqual([p["prices"]["c23"] for p in live], [122, 120.22, 120.22])
            self.assertNotIn("yahoo_minutes", c)
            self.assertEqual(a["training_gaps"], [])
            path = flow.SEEN / self.rec["entry_date"] / "1.json"
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["feed"], "iex+yahoo")
            flow._LIVE.clear()
            self.assertEqual(flow.payload()["picks"], live)
            replay = flow.payload(et("10:09"), replay=True)
            self.assertEqual(replay["seen"], live)
            self.assertIn("09:52", replay["missing"][0]["issue"])
            self.assertIn("issue", replay["picks"][0])
            self.assertEqual(get.call_count, 2)

    def test_yahoo_rejects_invalid_bars_wrong_day_and_unavailable_service(self):
        start = et("09:30")
        data = self._chart("A")
        with mock.patch.object(flow.requests, "get") as get:
            get.return_value.json.return_value = {"chart": {"result": [data]}}
            both = flow._yahoo_minutes("A", start, [14, 22])
            self.assertEqual([b["c"] for b in both], [121, 122])
            self.assertEqual(flow._yahoo_minutes("B", start, [14]), [])
            self.assertEqual(flow._yahoo_minutes("A", start + pd.Timedelta(days=1), [14]), [])
            q = data["indicators"]["quote"][0]
            for key, bad in (("close", None), ("volume", 0), ("open", -1), ("close", np.inf)):
                with mock.patch.dict(q, {key: [121, bad, 999]}):
                    self.assertEqual(flow._yahoo_minutes("A", start, [22]), [])
            data["timestamp"][1] += 60  # 09:53은 아직 끝나지 않은 봉
            self.assertEqual(flow._yahoo_minutes("A", start, [22]), [])
            get.side_effect = flow.requests.Timeout()
            with mock.patch.object(sa, "_fetch_window", side_effect=self._sparse_iex):
                a, b, c = flow.payload(et("09:53:03"))["picks"]
                self.assertIn("미확인", a["issue"])
                self.assertNotIn("early", b)
                self.assertIn("early", c)

    def test_slow_fallback_cannot_backdate_a_signal(self):
        clock = [et("09:53:57")]
        def slow(ticker, start, missing):
            clock[0] = et("09:54")
            return [minute(start, m, 121) for m in missing]
        with mock.patch.object(sa, "_fetch_window", side_effect=self._sparse_iex), \
                mock.patch.object(sa, "_clock", side_effect=lambda: clock[0]), \
                mock.patch.object(flow, "_yahoo_minutes", side_effect=slow):
            self.assertEqual(flow.payload()["status"], "expired")
        folder = flow.SEEN / self.rec["entry_date"]
        self.assertFalse((folder / "1.json").exists())
        self.assertFalse((folder / "2.json").exists())
        self.assertTrue((folder / "3.json").exists())

    def test_only_closed_days_extend_the_training_cache(self):
        self.assertEqual(flow._fit("2026-12-24")[1], 123)
        self.assertFalse(self.events)
        self.assertEqual(flow._fit("2026-12-28")[1], 124)
        self.assertEqual(len(self.events), 3)
        self.assertEqual(self.events[-1][2], et("10:04"))
        self.assertEqual(flow._fit("2026-12-28")[1], 124)
        self.assertEqual(len(self.events), 3)
        self.assertEqual(flow._fit("2026-12-30")[1:], (125, ["2026-12-29"]))

    def test_incomplete_training_ticker_is_disclosed_and_retried(self):
        def short_history(*args, **kwargs):
            bars = self.fetch(*args, **kwargs)
            if args[4] == "1Day":
                bars["B"] = bars["B"][1:]
            return bars
        with mock.patch.object(sa, "_fetch_window", side_effect=short_history):
            _, n, gaps = flow._fit("2026-12-28")
        self.assertEqual(n, 124)
        self.assertEqual(len(gaps), 1)
        self.assertIn("2026-12-24 B", gaps[0])
        self.assertFalse(any(flow.CACHE.iterdir()))
        self.assertEqual(flow._fit("2026-12-28")[1:], (124, []))

    def test_first_live_receipt_survives_restart_and_replay_never_overwrites(self):
        with mock.patch.object(sa, "_clock", return_value=et("09:53:02")):
            live = flow.payload()
        files = list(flow.SEEN.glob("*/*.json"))
        self.assertEqual(len(files), 3)
        originals = [p.read_bytes() for p in files]
        self.assertEqual(live["picks"][0]["training_days"], 123)
        self.assertEqual(len({p["model_sha256"] for p in live["picks"]}), 1)
        self.assertEqual(len(live["picks"][0]["model_sha256"]), 64)
        flow._LIVE.clear()
        with mock.patch.object(sa, "_clock", return_value=et("09:53:30")), \
                mock.patch.object(flow, "_late", side_effect=AssertionError("중복 조회")):
            self.assertEqual(flow.payload()["picks"], live["picks"])
        self.assertEqual(flow.payload(et("10:09"), replay=True)["seen"], live["picks"])
        self.assertEqual([p.read_bytes() for p in files], originals)
        text = json.loads(originals[0])
        text["pick"]["received_kst"] = sa._kst(et("09:54"))
        files[0].write_text(json.dumps(text), encoding="utf-8")
        self.assertEqual(flow.payload(et("10:09"), replay=True)["status"], "blocked")

    def test_real_deadline_crossed_while_request_in_flight(self):
        clock = [et("09:53:57")]
        def slow(*args):
            clock[0] = et("09:54")
            return [dict(ticker=s, early=True) for s in "ABC"]
        with mock.patch.object(sa, "_clock", side_effect=lambda: clock[0]), mock.patch.object(flow, "_late", side_effect=slow):
            d = flow.payload()
        self.assertEqual(d["status"], "expired")
        self.assertNotIn("picks", d)
        self.assertEqual([p.name for p in flow.SEEN.glob("*/*.json")], ["timeout.json"])
        self.assertIn("시한 초과", flow.scorecard(et("09:56"))["rows"][0]["note"])

    def test_initial_missing_bar_is_visible_after_late_recovery(self):
        actual = flow._inputs
        calls = []
        def partial(lock):
            rows = actual(lock)
            calls.append(1)
            if len(calls) == 1:
                rows[0]["issue"] = "5분 종가 없음"
            return rows
        with mock.patch.object(flow, "_inputs", side_effect=partial), mock.patch.object(flow, "_fit", wraps=flow._fit) as fit:
            self.assertEqual(flow.payload(et("09:51:05"))["status"], "ready")
            with mock.patch.object(sa, "_clock", return_value=et("09:53:02")):
                a = flow.payload()
            self.assertEqual(len(calls), 1)
            with mock.patch.object(sa, "_clock", return_value=et("09:53:07")):
                b = flow.payload()
            self.assertEqual(fit.call_count, 1)
        self.assertEqual(len(calls), 2)
        self.assertIn("issue", a["picks"][0])
        self.assertEqual(b["picks"][0]["received_kst"], sa._kst(et("09:53:07")))
        self.assertEqual(a["picks"][1:], b["picks"][1:])
        check = flow.payload(et("10:09"), replay=True)
        self.assertEqual(check["missing"][0]["received_kst"], sa._kst(et("09:53:02")))
        self.assertEqual(check["seen"][0], b["picks"][0])
        self.assertEqual(check["seen"][0]["prices"]["c23"], 120.22)

    def test_missing_bars_never_use_future_or_stale_bars_and_retry_keeps_rank(self):
        first = [dict(ticker="A", issue="봉 없음"), dict(ticker="B", early=True), dict(ticker="C", early=False)]
        second = [dict(ticker=s, early=False) for s in "ABC"]
        with mock.patch.object(flow, "_late", side_effect=[first, second]):
            self.assertIn("issue", flow.payload(et("09:53:02"))["picks"][0])
            for m in ("09:53:05", "09:53:57"):
                rows = flow.payload(et(m))["picks"]
                self.assertEqual([p["ticker"] for p in rows], list("ABC"))
                self.assertEqual([p["early"] for p in rows], [False, True, False])
        start = sa._session_open(self.rec["entry_date"])
        x = flow._inputs(flow._lock(self.rec))
        self.assertAlmostEqual(x[0]["pm_gap"], 119.94 / 122 - 1)
        prices = [minute(start, m, 99) for m in (14, 21, 23, 24)]
        one = flow.evaluate(None, x[:1], {"A": prices}, "iex")[0]
        self.assertNotIn("early", one)
        self.assertIn("09:52", one["issue"])

    def test_scorecard_does_not_rebuild_absent_first_decisions(self):
        self.assertEqual(flow.scorecard(et("09:53:59"))["total"], 0)
        summary = flow.scorecard(et("09:54"))
        self.assertEqual((summary["total"], summary["scored"], summary["cum"]), (1, 0, None))
        self.assertEqual(summary["rows"][0]["note"], "수신 기록 없음")
        self.assertFalse(self.events)
        self.assertFalse(flow.SEEN.exists())

    def test_scorecard_requires_exact_prices_and_shows_loss_despite_better_choice(self):
        lock = flow._lock(self.rec)
        flow._observation(lock, 1, dict(ticker="A", rank=1, received_kst=sa._kst(et("09:53:07")),
                                       edge_pp=.03, early=True))
        line = dict(decision_date=lock["t"], entry_date=lock["e"], exit_date=lock["exit"],
                    picks=[dict(ticker=s, entry=100, exit=96, ret=-.04, exit_type="open") for s in "ABC"], ret=-.04)
        prices = {s: [minute(et("09:30"), 0, 100), minute(et("09:30"), 24, 98)] for s in "ABC"}
        row = ae.score(line, dict.fromkeys("ABC", 0), prices)
        row.update(lock=ae._identity(self.rec), prepared_at=None)
        at = et("10:20", "2026-12-29")
        with mock.patch.object(sa, "ledger_rows", return_value={lock["t"]: row}):
            before = flow.scorecard(at - flow.MIN)
            self.assertEqual(before["rows"][-1]["note"], "채점 대기")
            self.assertNotIn("early", before["rows"][-1])
            score = flow.scorecard(at)
            self.assertEqual((score["received"], score["scored"], score["correct"], score["gains"]), (1, 1, 1, 0))
            self.assertAlmostEqual(score["cum"], -.02)
            self.assertAlmostEqual(score["t1"], -.04)
            row["picks"][0]["exit_type"] = "after_10"
            self.assertEqual(flow.scorecard(at)["scored"], 0)
            row["picks"][0].update(exit_type="open", ret_0954=None)
            self.assertEqual(flow.scorecard(at)["scored"], 0)
            row["lock"]["sha256"] = "changed"
            self.assertIn("대조 보류", flow.scorecard(at)["rows"][-1]["note"])
        self.assertFalse(self.events)

    def test_network_error_has_no_direction(self):
        with mock.patch.object(flow, "_fetch", side_effect=sa.SemiAccelError("시세 지연")):
            d = flow.payload(et("09:53:02"))
            self.assertFalse(flow.SEEN.exists())
            with mock.patch.object(sa, "_clock", return_value=et("09:53:02")):
                flow.payload()
            self.assertIn("준비 또는 조회 오류", flow.scorecard(et("09:54"))["rows"][0]["note"])
        self.assertEqual(d["status"], "blocked")
        self.assertNotIn("picks", d)


if __name__ == "__main__":
    unittest.main()
