"""배포본 6개의 동기화와 R1에 내장된 v2 기준의 원장 대조. v3 손절은 replay_v3.cjs에서 확인한다."""

import argparse
from collections import deque
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PINE = HERE.parent
ANALYSIS = PINE.parents[1]
STUDY = ANALYSIS / "soxs_execution_20261212"
RESULTS = STUDY / "results"
FILES = {
    # The prior edition under PINE is a frozen input to the 12/14–16 comparisons.
    "b50": ANALYSIS / "soxs_step_20261216/soxs_rest_and_go_v3.pine",
    "r1": ANALYSIS / "red_run_short_20261207/r1_soxs_v3.pine",
    "day": PINE / "soxs_keeps_going_v3.pine",
    "gap": PINE / "soxl_kimchi_gap_v3.pine",
    "low": ANALYSIS / "soxs_early_low_hold_20261211/soxs_low_rebound.pine",
}
ASTRA = ANALYSIS / "astra_20261214/gpt-6.3-astra-indicator-soxs.pine"
LIGHT_FILES = {**{k: FILES[k] for k in ("r1", "day", "gap")}, "astra": ASTRA}
CORE = HERE / "soxl_early.pine.inc"
BUNDLE = PINE / "SOXS-v2.html"
UI_START = "// ───── 공통 상태 표 ·"
UI_END = "// ───── 공통 상태 표 끝"
MIN = 60_000_000_000
INF = 2**63 - 1
JUL = pd.Timestamp("2026-07-01", tz="America/New_York").value


def ui_block(text):
    """다섯 지표가 공유하는 상태 표 블록(2026-12-14 통일). 줄 이름과 단계는 여기 한 곳에서만 정한다."""
    return text[text.index(UI_START) : text.index(UI_END)]


def sources(parse=False):
    src = {k: f.read_text(encoding="utf8") for k, f in FILES.items()}
    for k, text in src.items():
        assert text.startswith("//@version=6\n") and text.count("indicator(") == 1
        assert "strategy." not in text and 'input.time(timestamp("01 Jul 2026 00:00 -0400")' in text
        assert "input.symbol" not in text and ";-0." not in text
        if parse:
            from pynescript.ast import parse as parse_pine

            parse_pine(text)
            print(k, "구문 확인", flush=True)
    for name, start, end in (
        ("b50", "type Bucket", "// XNYS"),
        ("gap", "f_source(int", "sourceTicker ="),
        ("gap", "f_key(int", "f_clock(int"),
    ):
        block = src[name][src[name].index(start) : src[name].index(end)].strip()
        assert block in src["r1"], (name, "R1 내장 기본값과 공통 부분이 달라짐")
    assert len({ui_block(text) for text in src.values()}) == 1, "공통 상태 표 블록이 다섯 파일에서 다름"
    assert all(text.count("uiTable(") == 2 for text in src.values()), "지표마다 공통 표를 한 번만 그린다"
    assert 'downOnly = input.bool(false' in (PINE / "soxs_rest_and_go.pine").read_text(encoding="utf8")
    assert 'downOnly = input.bool(true' in src["b50"]
    assert 'stopMode = input.string(TIMED' in src["b50"]
    for field, width in (("stopPct", 8), ("midPct", 6), ("latePct", 4)):
        assert f"{field} = input.float({width}.0," in src["b50"]
    for phase, minutes in ((1, 180), (2, 480)):
        assert f"const int STEP{phase} = {minutes} * MINUTE_MS" in src["b50"]
    assert 'peerMode = input.string(OBSERVE' in src["r1"]
    assert all("rthOnly = input.bool(false" in src[k] for k in ("b50", "r1"))
    assert "compareWindow = input.bool(true" in src["day"]
    assert "showPreview = input.bool(true" in src["gap"]
    assert 'input.bool(false, "한국 08:00~24:00에만 진입"' in src["low"]
    assert "entered < stamp and stamp <" in src["r1"]
    assert "advancePeers(nextPeer, tau)" in src["r1"]
    assert "lastExitT := tc" in src["r1"] and "lastExitT := tau" not in src["r1"]
    return src


def check_lights(*, update=False):
    """네 배포본은 같은 SOXL 5분 판정식을 써야 한다. 표와 표본은 각자 다르다."""
    core = CORE.read_text(encoding="utf8").strip()
    start, end = core.splitlines()[0], core.splitlines()[-1]
    for key, path in LIGHT_FILES.items():
        text = path.read_text(encoding="utf8")
        assert text.count(start) == text.count(end) == 1, key
        i, j = text.index(start), text.index(end) + len(end)
        if update and text[i:j] != core:
            path.write_text(text[:i] + core + text[j:], encoding="utf8", newline="\n")
        else:
            assert text[i:j] == core, key


def check_bundle(scripts, *, update=False):
    """공통 표 5개와 별도 패널인 아스트라의 복사 페이지를 한 번에 확인한다."""
    check_lights()
    scripts = {**scripts, "astra": ASTRA.read_text(encoding="utf8")}
    files = {**FILES, "astra": ASTRA}
    page = BUNDLE.read_text(encoding="utf8")
    assert page.count('<script type="text/plain" id="source-') == len(scripts)
    for key, code in scripts.items():
        assert "</script" not in code.lower()
        tag = f'<script type="text/plain" id="source-{key}">'
        assert page.count(tag) == 1, key
        before, _, rest = page.partition(tag)
        embedded, end, after = rest.partition("</script>")
        button = f'data-key="{key}" data-file="{files[key].name}"'
        assert end and page.count(button) == 1, key
        if update:
            page = before + tag + code + end + after
        else:
            assert embedded == code, f"{key} 원본과 복사 페이지가 다릅니다. check_v2.py --sync 실행 필요"
    if update:
        BUNDLE.write_text(page, encoding="utf8", newline="\n")
        check_bundle(scripts)


def inside(t):
    return (int(t) // MIN + 540) % 1440 >= 480


def before(t, entries, local=False):
    # 같은 시각에 진입·청산한 건은 제외한다. 진입이 먼저였던 보유분에 한정한다.
    return sorted(e.rule for e in entries if e.rule != "r1" and e.entry < t < e.exit
                  and (not local or inside(e.entry)))


def choose(raw, accept):
    ready = 0
    result = []
    for e in raw.itertuples():
        if e.signal >= ready and accept(e):
            result.append(e.id)
            ready = e.ready
    return result


def check_ledger():
    base = pd.read_csv(RESULTS / "ledger.csv").query("scenario == 'chart'").sort_values("id")
    prior = pd.read_csv(ANALYSIS / "soxs_five_20261212/results/ledger.csv")
    prior = prior[(prior.variant == "base") & (prior.entry >= JUL)].sort_values(["entry", "rule"])
    assert base.rule.tolist() == prior.rule.tolist()
    assert base.groupby("rule").size().to_dict() == dict(b50=124, r1=142, day=59, gap=45, low=55)
    for col in ("entry", "exit", "entry_px"):
        np.testing.assert_allclose(base[col], prior[col], atol=1e-8, rtol=0)
    np.testing.assert_allclose(base.ret, prior.mark_ret, atol=1e-9, rtol=0)
    raw = pd.read_csv(RESULTS / "raw_signals.csv")
    assert len(raw) == 480 and raw.signal.ge(JUL).all()
    expected = pd.read_csv(RESULTS / "confirmation_ledger.csv").query("scenario == 'native'")
    ctx = pd.read_csv(RESULTS / "context.csv").set_index("id")
    rows = list(base.itertuples())
    for rec in rows:
        if rec.rule == "r1":
            names = ctx.at[rec.id, "other"]
            assert before(rec.entry, rows) == (names.split("|") if pd.notna(names) else [])
        assert inside(rec.entry) == ctx.at[rec.id, "kst_ok"]
    for rule in ("b50", "r1", "low"):
        candidates = raw[raw.rule == rule]
        ids = choose(candidates, lambda _: True)
        assert ids == candidates.loc[candidates.visible, "id"].tolist()
        assert raw.loc[ids, "entry"].tolist() == base[base.rule == rule].entry.tolist()
    r1 = raw[raw.rule == "r1"]
    for mode, local in (("once", False), ("kst_peers", True)):
        ids = choose(r1, lambda x: before(x.entry, rows, local))
        assert ids == expected[(expected.rule == "r1") & (expected.decision == mode)].id.tolist()
        print("R1", mode, len(ids), "진입 일치")
    low = base[base.rule == "low"]
    grouped = low.groupby(low.entry.map(inside))
    assert grouped.size().to_dict() == {True: 29, False: 26}
    assert np.isclose(np.prod(1 + low.ret), np.prod([np.prod(1 + group.ret) for _, group in grouped]))
    for x in base[base.rule == "gap"].itertuples():
        assert x.exit - x.entry == 44 * MIN
        et = pd.Timestamp(x.entry, tz="America/New_York")
        assert (et.hour, et.minute) == (9, 1)
        assert inside(x.entry) and inside(x.exit)
    assert not base[base.rule == "day"].exit.map(inside).any()
    print("기본 원장", len(base), "건 · 선행 보유, 한국 주문창, 갭 진입·청산 경계 확인")
    return base, raw, expected


def soxx_at(ends, values, t, asof):
    # Pine 요청은 진입 봉 마감 때도 실행된다. 그 봉 안에 나온 새 SOXX 종가는 건너뛴다.
    i = int(ends.searchsorted(asof, "right")) - 1
    j = i - int(i >= 0 and ends[i] > t)
    goal = t - 60 * MIN
    age = (ends[i] - goal) // MIN if i >= 0 else 0
    if j < 0 or age < 55 or age > 61 or not 0 <= t - ends[j] <= 5 * MIN:
        return None
    left, right = 1, int(age)
    while left < right:
        mid = (left + right) // 2
        if i < mid or ends[i - mid] <= goal:
            right = mid
        else:
            left = mid + 1
    old = i - left
    if old < 0 or not 0 <= goal - ends[old] <= 5 * MIN:
        return None
    return values[j] / values[old] - 1


def edges():
    # 5분은 유효, 6분은 제외. 미래 가격·거래가 없던 분 수에 영향받지 않는다.
    a = 120 * MIN
    for age in range(7):
        for stale in range(7):
            ends = np.array([a - (60 + stale) * MIN, a - age * MIN, a + MIN])
            answer = soxx_at(ends, [100, 90, 200], a, a + MIN)
            if max(age, stale) <= 5:
                assert np.isclose(answer, -0.1)
            else:
                assert answer is None
    ends = np.array([a - 60 * MIN, a, a + MIN])
    assert soxx_at(ends, [10, 10, 2], a, a + MIN) == 0
    from types import SimpleNamespace

    peers = [SimpleNamespace(rule="gap", entry=a, exit=a + MIN),
             SimpleNamespace(rule="day", entry=a - MIN, exit=a),
             SimpleNamespace(rule="low", entry=a - MIN, exit=a + MIN)]
    assert before(a, peers) == ["low"]
    assert inside(23 * 60 * MIN) and not inside((23 * 60 - 1) * MIN)
    assert not inside(15 * 60 * MIN) and inside((15 * 60 - 1) * MIN)


def raw_test(folder, base, raw, expected):
    sys.path.insert(0, str(STUDY))
    import sources as frozen
    from soxs_rest_and_go_mirror import Bucket

    manifest = frozen.manifest.verify(STUDY / "inputs_manifest.json", folder)
    print("입력 대조", frozen.manifest.sha12(manifest))
    sessions = frozen.xc.get_calendar("XNYS").schedule.loc["2025-01-02":"2026-12-18", ["open", "close"]]
    etf = frozen.Tape("SOXX", folder, sessions)
    flags = {}
    for e in raw[raw.rule == "b50"].itertuples():
        t = e.entry
        a, b = [int(etf.ends.searchsorted(k, "right") - 1) for k in (t - 60 * MIN, t)]
        ref = None
        if max(t - 60 * MIN - etf.ends[a], t - etf.ends[b]) <= 5 * MIN:
            ref = etf.c[b] / etf.c[a] - 1
        for clock in (t, t + MIN):
            value = soxx_at(etf.ends, etf.c, t, clock)
            assert value == ref, (e.id, clock, value, ref)
        flags[e.id] = ref is not None and ref < 0
    ids = choose(raw[raw.rule == "b50"], lambda e: flags[e.id])
    fixed = expected[(expected.rule == "b50") & (expected.decision == "once")]
    assert ids == fixed.id.tolist()
    print("B50 v2", len(flags), "건의 양 끝 시각 대조 · 필터 적용", len(ids), "건 일치")

    # Pine과 같은 방식으로 SOXS 1분을 한 번씩 읽어 각 지표의 보유 구간을 만든다.
    # 연구 엔진의 특수한 04:00 가격 보정 대신 TV 방식으로 원시 봉 자체를 읽는다.
    s, l = [frozen.read_minutes(sym, folder) for sym in ("SOXS", "SOXL")]
    l = l.set_index(l.start.dt.as_unit("ns").astype("int64"))
    s["ns"] = s.start.dt.as_unit("ns").astype("int64")
    ss = s.set_index("ns")
    opens, closes = [pd.DatetimeIndex(sessions[k]).as_unit("ns").asi8 for k in ("open", "close")]
    full = closes - opens == 390 * MIN
    observed = {k: [] for k in ("day", "gap", "low", "b50")}
    recent = deque(maxlen=5)
    prev = None
    for i, (a, b) in enumerate(zip(opens, closes)):
        if b > frozen.END:
            break
        if b < JUL - 20 * 1440 * MIN:
            continue
        if a >= JUL:
            if full[i] and len(recent) == 5 and recent[-1] > sum(recent) / 5:
                observed["day"].append((a, b))
            judge, buy = a - 31 * MIN, a - 30 * MIN
            if all(k in l.index and l.at[k, "volume"] > 0 for k in (prev - MIN, judge, buy)):
                if buy in ss.index and ss.at[buy, "volume"] > 0 and l.at[judge, "close"] / l.at[prev - MIN, "close"] >= 1.03 - 1e-12:
                    observed["gap"].append((buy + MIN, a + 15 * MIN))
        if full[i]:
            recent.append(ss.at[b, "open"] if b in ss.index else ss.at[b - MIN, "close"])
        prev = b
    two, three = Bucket(), Bucket()
    free = reds = 0
    b_at = l_at = wait = bottom = last = None
    low_wait = fired = False
    k = int(opens.searchsorted(JUL))
    frame = s.loc[s.ns >= JUL - 1440 * MIN, ["ns", "open", "high", "low", "close"]]
    for ts, o, high, low, c in frame.itertuples(index=False, name=None):
        end = ts + MIN
        if ts >= JUL:
            while ts >= closes[k]:
                if l_at is not None:
                    px = o if ts == closes[k] else last_close
                    if px <= stop or px >= target or k == finish:
                        observed["low"].append((l_at, closes[k]))
                        l_at = None
                bottom, low_wait, fired = None, False, False
                k += 1
            if opens[k] <= ts < closes[k]:
                if bottom is None or low < bottom:
                    bottom, low_at = low, ts
                if low_wait:
                    l_at, target, stop, finish, low_wait = ts, o * 1.02, o * .90, k + 1, False
                if l_at is not None and (high >= target or low <= stop):
                    observed["low"].append((l_at, end))
                    l_at = None
                if (full[k] and not fired and low_at < opens[k] + 120 * MIN
                        and ts < closes[k] - MIN and c >= bottom * 1.07):
                    fired, low_wait = True, l_at is None
        if b_at is not None and ts >= limit:
            observed["b50"].append((b_at, limit))
            b_at, free = None, limit + 1
        if wait is not None:
            if ts < wait + 5 * MIN and inside(ts):
                b_at, take, limit = ts, o * 1.02, closes[closes.searchsorted(ts, "right") + 1]
            wait = None
        if b_at is not None and high >= take * 1.0002:
            observed["b50"].append((b_at, end))
            b_at, free = None, end
        two.feed(ts, 2 * MIN, o, high, low, c)
        three.feed(ts, 3 * MIN, o, high, low, c)
        reds = (reds if last and ts - last <= 30 * MIN else 0) + 1 if c < o else 0
        if (end >= JUL and reds == 2 and b_at is None and end >= free
                and (inside(end) or inside(end + 4 * MIN)) and two.fresh(end) and three.fresh(end)
                and two.rise5 is not None and two.rise5 >= .005 and three.green_run >= 5):
            wait = end
        last, last_close = ts, c
    if b_at is not None:
        observed["b50"].append((b_at, INF))
    if l_at is not None:
        observed["low"].append((l_at, INF))
    for rule, pairs in observed.items():
        basis = base[base.rule == rule]
        assert [a for a, _ in pairs] == basis.entry.tolist(), (rule, set(a for a, _ in pairs) ^ set(basis.entry))
        diffs = [(frozen.kst(a), int((b - x) / MIN)) for (a, b), x in zip(pairs, basis.exit) if b != x]
        if rule == "b50":
            assert diffs == [("2026-11-18 17:15", -1)], diffs
        else:
            assert not diffs, (rule, diffs)
        print(rule, "v2", len(pairs), "진입 대조 · 청산 시각 차이(한국, 분)", diffs)
    rows = list(base.itertuples())
    stale = 0
    endtimes = s.ns.to_numpy() + MIN
    for ts in raw.loc[raw.rule == "r1", "entry"]:
        late = ts - endtimes[endtimes.searchsorted(ts, "right") - 1] > 5 * MIN
        stale += int(late)
        for local in (True, False):
            peers = sorted(name for name, pairs in observed.items()
                           if not late and any(a < ts < b and (not local or inside(a)) for a, b in pairs))
            assert peers == before(ts, rows, local), (ts, peers)
    print("R1 전체 후보", len(raw[raw.rule == "r1"]), "선행 판정 대조 · 1분 이력 5분 초과", stale)

    # 오늘도 간다의 다음 창 비교는 실제 첫 분봉 시각만 대조한다. 호가 성과를 복제하지 않는다.
    t = s.ns[(s.volume > 0) & (s.open > 0) & frozen.tradable(s.ns)].to_numpy()
    day = base[base.rule == "day"]
    nxt = pd.read_csv(RESULTS / "alert_ledger.csv").query("scenario == 'preview' and rule == 'day'")
    assert nxt.entry.tolist() == day.entry.tolist()
    assert t[t.searchsorted(day.exit.to_numpy() + MIN)].tolist() == nxt.exit.tolist()
    print("오늘도 간다 · 다음 한국 주문창 첫 분봉", len(nxt), "건 일치")


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--parse", action="store_true", help="pynescript로 여섯 소스 구문 확인")
    args.add_argument("--sync", action="store_true", help="복사 페이지에 여섯 소스 원문 반영")
    args.add_argument("--raw", type=Path, help="기존 soxs_execution 연구의 작업 트리 밖 입력 폴더")
    options = args.parse_args()
    check_lights(update=options.sync)
    scripts = sources(options.parse)
    if options.parse:
        from pynescript.ast import parse as parse_pine

        parse_pine(ASTRA.read_text(encoding="utf8"))
        print("astra 구문 확인", flush=True)
    check_bundle(scripts, update=options.sync)
    edges()
    records = check_ledger()
    if options.raw:
        raw_test(options.raw, *records)
