"""나스닥 가속 탭 '상위 20 — 무슨 회사·최근 뉴스'(desk/accel_context.py, docs/desk_system.md §19.1).
네트워크 없이 뉴스 받기를 바꿔 끼운다. 기사 제목은 2026-12-17~18 Alpaca 뉴스에서 실제로 받은 것이다."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

import watchlist
from desk import accel_context as ac
from desk import semi_accel as sa

ROOT = Path(__file__).resolve().parents[1]


def item(sym, headline, when="2026-12-18T15:00:00Z", summary="", symbols=None, nid=None, url="https://example.com/a"):
    return {"id": nid or hash((sym, headline, when)), "created_at": when, "headline": headline, "summary": summary,
            "source": "fiscal.ai", "url": url, "symbols": symbols or [sym]}


class ClassifyTests(unittest.TestCase):
    def test_real_headlines(self):
        cases = {
            "Raymond James Upgrades American Airlines to Outperform": ("등급 상향", "pos"),
            "KeyBanc Downgrades Akamai Technologies to Sector Weight": ("등급 하향", "neg"),
            "Evercore ISI Adjusts Price Target on AppLovin to $600 From $540": ("목표가 상향", "pos"),
            "Morgan Stanley Adjusts T-Mobile US Price Target to $180 From $196": ("목표가 하향", "neg"),
            "Wells Fargo Raises Zscaler Price Target to $315": ("목표가 상향", "pos"),
            "Rocket Lab Completes First Mission Under $266 Million U.S. Space Force Contract": ("수주·계약", "pos"),
            "Rocket Lab Completes Acquisition of Iridium Communications": ("인수·합병", "neu"),
            "Tesla Awarded $40 Million Texas Semiconductor Innovation Fund Grant": ("보조금·지원", "pos"),
            "Coinbase Discloses Security Incident at Third-Party Identity Provider": ("사고·보안", "neg"),
            "Reports of New York Attorney General Investigation into Palantir": ("규제·소송", "neg"),
            "CrowdStrike Holdings CEO George Kurtz Sells Shares Worth $4.66 Million": ("내부자 매도", "neg"),
            "Akamai Technologies Insider Executes Share Sale": ("내부자 매도", "neg"),
            "Comcast Announces Fourth Quarter and Full Year 2026 Earnings Conference Call": ("실적 일정", "neu"),
            "Daiwa Securities Initiates Coverage on Anthropic with Buy Rating": ("매수 의견 개시", "pos"),
            "Bank of America Resumes Coverage of Akamai Technologies": ("커버리지 개시", "neu"),
            "Analyst Maintains Buy Rating on Starbucks": ("매수 의견 유지", "neu"),
            "Fortinet Partners with Google to Test Gemini Titanium Cybersecurity Model": ("제휴", "pos"),
            "Robinhood Launches AI Connector Supporting Muse, ChatGPT, and Grok": ("신제품·출시", "pos"),
            "Anthropic in Talks to Raise $17 Billion for Nvidia Chip Procurement": ("자금 조달", "neu"),
            "Micron Beats Fiscal Q1 Estimates on HBM Demand": ("실적 호조", "pos"),
            "Robinhood Applies to Establish National Trust Bank": ("기타", "neu"),
        }
        for headline, want in cases.items():
            with self.subTest(headline=headline):
                self.assertEqual(ac.classify(headline), want)

    def test_target_direction_from_summary_when_headline_has_no_numbers(self):
        self.assertEqual(ac.classify("Goldman Sachs Adjusts Price Target on T-Mobile US",
                                     "Goldman Sachs has revised its price target from $200 to $185."), ("목표가 하향", "neg"))
        self.assertEqual(ac.classify("Seaport Global Securities Adjusts Tesla Price Target", "revised."),
                         ("목표가 조정", "neu"))

    def test_weight_orders_directional_over_neutral_over_light(self):
        self.assertGreater(ac.weight("목표가 상향", "pos"), ac.weight("인수·합병", "neu"))
        self.assertGreater(ac.weight("인수·합병", "neu"), ac.weight("실적 일정", "neu"))
        self.assertEqual(ac.weight("기타", "neu"), 0)


class RelevanceTests(unittest.TestCase):
    def test_ticker_collisions_are_dropped(self):
        aal = ac.profile("AAL")["aliases"]
        self.assertFalse(ac.relevant(item("AAL", "Anglo American Faces Regulatory Charges Over Water Discharges"), "AAL", aal))
        self.assertTrue(ac.relevant(item("AAL", "Raymond James Upgrades American Airlines to Outperform"), "AAL", aal))
        ant = ac.profile("ANT")["aliases"]
        self.assertFalse(ac.relevant(item("ANT", "Anteros Metals Inc. Announces Winter Drilling Program"), "ANT", ant))
        self.assertTrue(ac.relevant(item("ANT", "Daiwa Securities Initiates Coverage on Anthropic"), "ANT", ant))

    def test_name_in_summary_counts_and_word_boundaries(self):
        sbux = ac.profile("SBUX")["aliases"]
        self.assertTrue(ac.relevant(item("SBUX", "Howard Schultz Joins Pura Vida", summary="Former Starbucks leader ..."),
                                    "SBUX", sbux))
        gm = ac.profile("GM")["aliases"]
        self.assertFalse(ac.relevant(item("GM", "Segment margins improve"), "GM", gm))   # 'gm'이 낱말 안에만 있음
        self.assertTrue(ac.relevant(item("GM", "GM recalls trucks"), "GM", gm))

    def test_roundup_needs_name_in_headline(self):
        syms = ["TSLA", "AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL"]
        aliases = ac.profile("TSLA")["aliases"]
        self.assertFalse(ac.relevant(item("TSLA", "Stocks to watch this week", summary="Tesla, Apple ...", symbols=syms),
                                     "TSLA", aliases))
        self.assertTrue(ac.relevant(item("TSLA", "Tesla leads megacaps higher", symbols=syms), "TSLA", aliases))

    def test_unknown_ticker_is_not_filtered(self):
        p = ac.profile("ZZZZ", {"ZZZZ": "Zeta Corp"})
        self.assertFalse(p["known"])
        self.assertEqual(p["name"], "Zeta Corp")
        self.assertTrue(ac.relevant(item("ZZZZ", "Anything"), "ZZZZ", p["aliases"]))


class AssembleTests(unittest.TestCase):
    CLOSE = pd.Timestamp("2026-12-18 16:00", tz="America/New_York")
    START = pd.Timestamp("2026-12-16 16:00", tz="America/New_York")

    def test_groups_peers_tags_and_limits(self):
        tickers = ["CRWD", "ZS", "AAL", "FTNT", "ZZZZ"] + [f"X{i}" for i in range(30)]
        raw = [
            item("CRWD", "Wells Fargo Adjusts Price Target on CrowdStrike Holdings to $280 From $265", "2026-12-18T14:00:00Z"),
            item("CRWD", "CrowdStrike Holdings CEO George Kurtz Sells Shares Worth $4.66 Million", "2026-12-18T02:00:00Z"),
            item("CRWD", "CrowdStrike Announces Earnings Conference Call", "2026-12-17T12:00:00Z"),
            item("CRWD", "CrowdStrike Partners with Google", "2026-12-17T13:00:00Z"),
            item("CRWD", "CrowdStrike Upgraded at Bank", "2026-12-18T23:00:00Z"),   # 결정일 종가(21:00Z) 뒤
            item("AAL", "Anglo American Faces Regulatory Charges", "2026-12-18T14:00:00Z"),
            item("ZS", "Wells Fargo Raises Zscaler Price Target to $315", "2026-12-18T14:00:00Z"),
            item("ZS", "Wells Fargo Raises Zscaler Price Target to $315", "2026-12-18T14:00:00Z", nid="dup"),
        ]
        raw[-1]["id"] = raw[-2]["id"]   # 같은 기사 두 번(쪽 경계)
        out = ac.assemble("2026-12-18", tickers, raw, self.CLOSE, self.START, {"ZZZZ": "Zeta Corp"})
        by = {x["ticker"]: x for x in out["items"]}
        self.assertEqual(out["top_n"], ac.TOP_N)
        self.assertEqual(out["flow"], [{"group": "사이버보안", "tickers": ["CRWD", "ZS", "FTNT"]}])
        self.assertEqual(by["CRWD"]["peers"], ["ZS", "FTNT"])
        self.assertEqual(by["CRWD"]["news_total"], 5)
        self.assertEqual(by["CRWD"]["news_before"], 4)
        self.assertEqual(len(by["CRWD"]["news"]), ac.PER_TICKER)
        # 결정 전 방향 있는 재료(목표가 상향·내부자 매도·제휴)를 고르고, 일정·결정 뒤 기사는 밀린다. 보이는 순서는 최신순
        self.assertEqual([n["tag"] for n in by["CRWD"]["news"]], ["목표가 상향", "내부자 매도", "제휴"])
        self.assertNotIn("등급 상향", [t["tag"] for t in by["CRWD"]["tags"]])   # 결정 뒤는 꼬리표 집계에서 뺀다
        self.assertEqual(by["AAL"]["news_total"], 0)                            # 티커만 겹친 기사
        self.assertEqual(by["ZS"]["news_total"], 1)                             # 중복 제거
        self.assertEqual(out["missing_profiles"], ["ZZZZ"] + [f"X{i}" for i in range(15)])
        self.assertNotIn("news", by["X29"])                                     # 20위 밖은 설명만
        self.assertNotIn("aliases", by["CRWD"])

    def test_after_decision_flag(self):
        raw = [item("CRWD", "CrowdStrike Upgraded at Bank", "2026-12-18T21:00:01Z")]
        out = ac.assemble("2026-12-18", ["CRWD"], raw, self.CLOSE, self.START)
        self.assertTrue(out["items"][0]["news"][0]["after_decision"])
        self.assertEqual(out["items"][0]["tags"], [])

    def test_without_news(self):
        out = ac.assemble("2026-12-18", ["CRWD", "ZS"], None, self.CLOSE, self.START)
        self.assertNotIn("news", out["items"][0])
        self.assertEqual(out["flow"][0]["tickers"], ["CRWD", "ZS"])

    def test_non_http_url_is_dropped(self):
        self.assertIsNone(ac._slim({"url": "javascript:alert(1)", "headline": "x"})["url"])
        self.assertEqual(ac._slim({"url": "https://a.b/c"})["url"], "https://a.b/c")


class PayloadTests(unittest.TestCase):
    NOW = pd.Timestamp("2026-12-19 11:30", tz="Asia/Seoul")

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        patcher = mock.patch.object(ac, "FOLDER", Path(self.tmp.name))
        patcher.start()
        self.addCleanup(patcher.stop)
        names = mock.patch.object(ac, "listed_names", return_value={})
        names.start()
        self.addCleanup(names.stop)

    def test_window_is_two_sessions_before_decision_close(self):
        start, close = ac.window("2026-12-18")
        self.assertEqual(start, pd.Timestamp("2026-12-16 16:00", tz="America/New_York"))
        self.assertEqual(close, pd.Timestamp("2026-12-18 16:00", tz="America/New_York"))

    def test_cache_force_and_fallback(self):
        calls = []

        def fetch(symbols, start, end):
            calls.append(list(symbols))
            return [item("RKLB", "Rocket Lab Wins Space Force Contract")]

        out = ac.payload("2026-12-18", ["RKLB", "AXON"], now=self.NOW, fetch=fetch)
        self.assertEqual(calls, [["RKLB", "AXON"]])
        self.assertEqual(out["items"][0]["news"][0]["tag"], "수주·계약")
        self.assertIsNone(out["note"])
        ac.payload("2026-12-18", ["RKLB", "AXON"], now=self.NOW, fetch=fetch)
        self.assertEqual(len(calls), 1)                                   # 30분 캐시
        ac.payload("2026-12-18", ["RKLB", "AXON"], force=True, now=self.NOW, fetch=fetch)
        self.assertEqual(len(calls), 2)

        def broken(*_):
            raise sa.SemiAccelError("응답 오류 500")

        stale = ac.payload("2026-12-18", ["RKLB", "AXON"], force=True, now=self.NOW, fetch=broken)
        self.assertIn("저장본", stale["note"])
        self.assertEqual(stale["items"][0]["news_total"], 1)
        fresh = ac.payload("2026-12-18", ["CRWD"], now=self.NOW, fetch=broken)   # 다른 상위 20 → 저장본 없음
        self.assertIn("회사 설명과 업종 흐름만", fresh["note"])
        self.assertNotIn("news", fresh["items"][0])

    def test_request_validation(self):
        with self.assertRaises(sa.SemiAccelError):
            ac.payload("12/18", ["RKLB"], now=self.NOW, fetch=lambda *a: [])
        with self.assertRaises(sa.SemiAccelError):
            ac.payload("2026-12-18", ["rklb;drop"], now=self.NOW, fetch=lambda *a: [])
        with self.assertRaises(sa.SemiAccelError):
            ac.payload("2026-12-18", [""], now=self.NOW, fetch=lambda *a: [])
        with self.assertRaises(sa.SemiAccelError):   # 일요일 — 미국 거래일이 아님
            ac.payload("2026-12-20", ["RKLB"], now=self.NOW, fetch=lambda *a: [])
        out = ac.payload("2026-12-18", ["rklb", "RKLB", " axon "], now=self.NOW, fetch=lambda *a: [])
        self.assertEqual([x["ticker"] for x in out["items"]], ["RKLB", "AXON"])
        json.dumps(out, allow_nan=False)


class ProfileTableTests(unittest.TestCase):
    def test_every_profile_is_well_formed(self):
        for t, row in watchlist.COMPANY_PROFILES.items():
            with self.subTest(ticker=t):
                group, names, desc = row
                self.assertIn(group, watchlist.PROFILE_GROUPS)
                self.assertTrue(names.split("|")[0].strip())
                self.assertTrue(desc.strip())
                self.assertRegex(t, r"^[A-Z][A-Z0-9.]{0,6}$")
        g, name, aliases, desc = watchlist.company_profile("GOOGL")
        self.assertEqual((g, name), ("빅테크·AI", "Alphabet"))
        self.assertIn("Google", aliases)
        self.assertIsNone(watchlist.company_profile("ZZZZ"))

    def test_first_official_record_is_fully_described(self):
        # 2026-12-18 나스닥 상위 100 첫 공식 잠금(§19)의 멤버 100종목 모두 설명이 있어야 한다(작성 범위 확인).
        rec = json.loads((ROOT / "data/derived/desk/semi_accel/n100/picks/2026-12-18.json").read_text(encoding="utf-8"))
        members = [m["ticker"] for m in rec["universe"]["members"]]
        self.assertEqual(len(members), 100)
        self.assertEqual([t for t in members if t not in watchlist.COMPANY_PROFILES], [])


if __name__ == "__main__":
    unittest.main()
