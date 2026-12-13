"""새 표본을 만들지 않고 기존 원장의 입력, 분봉 신호와 체결을 대조한다."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "soxs_b50_stop_20261214"
VERIFY = HERE.parent / "raw_rescan_20261211" / "pine" / "verify"
sys.path[:0] = [str(PRIOR), str(VERIFY)]
from backtest import END, JUL, MIN, ROOT, SOXX_FILES, kst
from gbrc import manifest

# The earlier study is immutable. Only these snapshots take part in comparisons.
CHECK = ("soxx", "ledger", "grid", "forward", "daily", "stops", "training", "forward_ledger", "omit_week")


def pin(scratch):
    old = manifest.verify(PRIOR / "soxx_manifest.json", scratch)
    files = [scratch / item["path"] for item in old["files"]]
    for src in [PRIOR / "results/soxx" / (name + ".csv") for name in CHECK] + [
        VERIFY.parent / "soxs_rest_and_go.pine", VERIFY / "soxs_rest_and_go_mirror.py"
    ]:
        dst = scratch / src.relative_to(ROOT)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(src.read_bytes().replace(b"\r\n", b"\n"))
        files.append(dst)
    path = HERE / "inputs_manifest.json"
    if not path.exists():
        original = manifest.ROOT
        try:
            manifest.ROOT = scratch
            manifest.write(path, files, provider="Alpaca SIP·BOATS SOXS·SOXX 1분, XNYS, B50 v2, 이전 대조 원장(LF)")
        finally:
            manifest.ROOT = original
    data = manifest.verify(path, scratch)
    paths = {e["path"] for e in data["files"]}
    text = "\n".join(f"{e['path']} {e['sha256']}" for e in data["files"])
    if paths != {p.relative_to(scratch).as_posix() for p in files} or (
        hashlib.sha256(text.encode()).hexdigest() != data["combined_sha256"]
    ):
        raise manifest.ManifestMismatch("검증 파일 경로 또는 합산 해시 불일치")
    return manifest.sha12(data)


def from_bars(m, x, signals, filtered, soxx):
    """Build the raw triggers using the archived Pine bucket logic, and check SOXX by clock keys."""
    import soxs_rest_and_go_mirror as pine

    holidays = pine.close_days(pine.PINE.read_text(encoding="utf8"))
    pine.check_calendar(holidays)
    two, three = pine.Bucket(), pine.Bucket()
    prev = red = 0
    observed = []
    for i in range(m.t.searchsorted(JUL - 1440 * MIN), m.n):
        t = int(m.t[i])
        end = t + MIN
        o, h, l, c = m.o[i], m.h[i], m.l[i], m.c[i]
        two.feed(t, 2 * MIN, o, h, l, c)
        three.feed(t, 3 * MIN, o, h, l, c)
        red = 0 if c >= o else 1 + (red if t - prev <= pine.GAP else 0)
        prev = t
        if (red != 2 or end < JUL or not two.fresh(end) or not three.fresh(end)
                or two.rise5 is None or two.rise5 < .005 or three.green_run < 5):
            continue
        j = i + 1
        while j < m.n and not m.ok[j]:
            j += 1
        if j < m.n and m.t[j] < end + pine.FILL and pine.allowed(int(m.t[j])):
            observed.append((end, int(m.t[j]), j))
    assert [(s, t) for s, t, _ in observed] == [(r.signal, r.entry) for r in signals]

    prices = dict(zip(x.ends[x.ends >= JUL - 1440 * MIN], x.c[x.ends >= JUL - 1440 * MIN]))
    def latest(t):
        return next((u for u in range(t, t - 6 * MIN, -MIN) if u in prices), None)

    ok, rejected = [], 0
    audit = pd.read_csv(soxx).set_index("id")
    for r, (s, t, j) in zip(signals, observed, strict=True):
        a, b = latest(t - 60 * MIN), latest(t)
        row = audit.loc[r.id]
        if a is None or b is None:
            assert not row.valid and not row.eligible
            rejected += 1
            continue
        assert row.valid and (row.then_kst, row.now_kst) == (kst(a), kst(b))
        np.testing.assert_allclose([row.old, row["last"]], [prices[a], prices[b]], rtol=0, atol=1e-8)
        assert row.eligible == (prices[b] < prices[a])
        if prices[b] < prices[a]:
            deadline = pine.deadline_for(t, 2, holidays)
            assert deadline is not None
            ok.append((r.id, s, t, j, deadline))
    assert [r[0] for r in ok] == [r.id for r in filtered]
    return ok, rejected


def minute_check(sim, accepted, widths, scratch):
    """Scalar event loop independent of resolve(), run(), numbers() and clock.curve()."""
    m = sim.tape
    results = []
    base = pd.read_csv(scratch / SOXX_FILES[-1].relative_to(ROOT))
    base = base.query("decision == 'once' and scenario == 'native' and rule == 'b50'")
    assert len(base) == 100 and base.id.tolist() == [t.id for t in sim.run(0)]
    assert base.exit.tolist() == [t.exit for t in sim.run(0)]
    np.testing.assert_allclose(base.ret, [t.ret(m) for t in sim.run(0)], rtol=0, atol=1e-9)
    for pct in widths:
        expected = sim.run(pct)
        free, count = JUL, 0
        cash = peak = 1.
        dd = 0.
        for ident, signal, t, i, deadline in accepted:
            if signal < free:
                continue
            paid = float(m.o[i])
            target, line = paid * 1.02, paid * (1 - pct / 100)
            for j in range(i, m.n):
                if m.t[j] >= deadline:
                    kind, at = "close", deadline
                    price = m.o[j] if m.t[j] == deadline else m.c[j-1]
                elif pct > 0 and m.l[j] <= line:
                    kind, at, price = "stop", int(m.t[j]) + MIN, min(line, m.o[j])
                elif m.h[j] >= target * 1.0002:
                    kind, at, price = "target", int(m.t[j]) + MIN, target
                else:
                    mark = cash * m.c[j] / paid
                    peak = max(peak, mark)
                    dd = min(dd, mark / peak - 1)
                    continue
                break
            else:
                raise AssertionError(f"자료 끝 미청산 여부 재검토 {pct} {ident}")
            q = expected[count]
            assert (q.id, q.entry, q.exit, q.why) == (ident, t, at, kind)
            assert abs(q.paid - paid) < 1e-10 and abs(q.sold - price) < 1e-10
            cash *= price / paid
            peak = max(peak, cash)
            dd = min(dd, cash / peak - 1)
            free = at + int(kind == "close")
            count += 1
        assert count == len(expected) and free <= END
        results.append(dict(pct=pct, n=count, cum=cash - 1, mdd=dd))
    return pd.DataFrame(results)


def match_legacy(scratch, work):
    """Compare all fields, even those which aren't shown in the condensed report."""
    old = scratch / (PRIOR / "results/soxx").relative_to(ROOT)
    counts = {}
    for kind in CHECK:
        # Compare serialized cells; an extra scenario can change pandas' inferred numeric dtype.
        a = pd.read_csv(old / (kind + ".csv"), dtype=str, keep_default_na=False)
        b = pd.read_csv(work / (kind + ".csv"), dtype=str, keep_default_na=False)
        if kind == "daily":
            b = b[a.columns]
        for col in ("mode", "scenario"):
            if col in a:
                b = b.loc[b[col].isin(a[col].unique())]
        if "mode" in a:  # the earlier 3-mode study printed lag1 before rth_stop
            a = a.sort_values("mode", kind="stable")
            b = b.sort_values("mode", kind="stable")
        pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True), check_exact=True)
        counts[kind] = int(len(a))
    return counts
