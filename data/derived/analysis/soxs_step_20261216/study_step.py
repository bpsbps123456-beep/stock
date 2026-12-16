"""Replay only the SOXS rest-and-go v3 high-volatility stop multipliers."""

from __future__ import annotations

from copy import copy
from dataclasses import replace
from pathlib import Path
import json
import shutil
import sys
import tempfile
from unittest.mock import patch

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
PREV = HERE.parent / "soxs_slot_20261216"
LOCK = HERE / "inputs_manifest.json"
sys.path.insert(0, str(PREV))
import lab  # noqa: E402
import slot_signals  # noqa: E402
import slot_stress  # noqa: E402
from sealed import full, LAST, MIN, manifest, base  # noqa: E402
from study_atr import JUL, OCT, DEC, ET, MONTHS, book, numbers, kst  # noqa: E402

GRID = (1.0, 1.5, 2.0, 2.5)
CASES = ("lag1", "chart", "lag0", "lag5", "regular", "same")
WINDOWS = {w: lab.PERIODS[w] for w in ("Q3", "Q4", "Oct", "Nov", "Dec", "H2")}
K = "Asia/Seoul"


def lock():
    # The earlier study's manifest fixes all raw minute bars and calendar files.
    prior = json.loads((PREV / "inputs_manifest.json").read_text(encoding="utf8"))
    assert manifest.sha12(prior) == "7785c65f87d0"
    files = [ROOT / row["path"] for row in prior["files"]]
    files += [
        HERE / "BRIEF.md",
        *(
            PREV / f
            for f in (
                "inputs_manifest.json",
                "sealed.py",
                "lab.py",
                "slot_signals.py",
                "slot_stress.py",
                "results.csv",
                "sensitivity.csv",
                "ledger.csv",
                "sensitivity_ledger.csv",
            )
        ),
    ]
    with tempfile.TemporaryDirectory(prefix="gbrc_step_input_") as d:
        tmp = Path(d)
        copies = []
        for f in files:
            dst = tmp / f.relative_to(ROOT)
            dst.parent.mkdir(parents=True, exist_ok=True)
            if f.suffix == ".parquet":
                shutil.copyfile(f, dst)
            else:
                dst.write_bytes(f.read_bytes().replace(b"\r\n", b"\n"))
            copies.append(dst)
        with patch.object(manifest, "ROOT", tmp):
            manifest.verify(PREV / "inputs_manifest.json", tmp)
            if not LOCK.exists():
                manifest.write(
                    LOCK,
                    copies,
                    provider="SOXS/SOXX SIP and BOATS, XNYS and 22nd study controls. LF text.",
                )
                LOCK.write_bytes(LOCK.read_bytes().replace(b"\r\n", b"\n"))
            obj = manifest.verify(LOCK, tmp)
            assert manifest.build(copies)["combined_sha256"] == obj["combined_sha256"]
    return manifest.sha12(obj)


def save(name, rows):
    data = pd.DataFrame(rows).to_csv(index=False, lineterminator="\n", float_format="%.14g").encode()
    assert len(data) < 10_000_000
    (HERE / (name + ".csv")).write_bytes(data)


def replay(m, x, k, end=LAST, original=None, only_main=False):
    # Scale the original 8/6/4% stages. Only the entry determines regime and multiplier.
    value = k if callable(k) else lambda t: k
    factors = {mult: np.where(m.rank >= 0.5, mult, 1.0) for mult in GRID}

    def fill(tape, s, _policy, case):
        mult = value(s.plan)
        with patch.object(tape, "factor", factors[mult]):
            row = lab.one(tape, s, "double" if mult > 1 else "base", case)
        used = mult if m.rank[s.i] >= 0.5 else 1.0
        assert abs(row.initial - 0.08 * used) < 1e-12
        assert m.atime[s.i] <= row.entry
        return replace(row, id=s.plan, policy=str(mult))

    with patch.object(base, "END", end):
        # The original chart watches the entry minute and changes its next alert after a new exit.
        chart = slot_signals.rest(m, x, lambda tape, s: slot_stress.minute_trade(tape, s, "step", fill))
        groups = {"chart": chart}
        for case, lag in (("lag1", 1), ("lag0", 0), ("lag5", 5), ("regular", 1), ("same", 1)):
            if only_main and case != "lag1":
                continue
            source = original if case == "same" and original is not None else chart
            alerts = [("v3", d.plan, d.exit) for d in source]
            signals = lab.orders(m, alerts, lag)["v3"]
            groups[case] = [
                fill(m, s, None, "regular" if case == "regular" else "main") for s in signals
            ]
    assert all(len({t.id for t in values}) == len(values) for values in groups.values())
    return groups


def match(m, pools):
    ref = base.read(PREV / "results.csv")
    extra = base.read(PREV / "sensitivity.csv")
    old = base.read(PREV / "ledger.csv").query("rule=='v3' and window in ['Q3','Q4','Dec']")
    new = base.read(PREV / "sensitivity_ledger.csv").query("rule=='v3'")
    total = 0
    for k, pol in ((1.0, "base"), (2.0, "double")):
        for case in ("chart", "lag1", "same"):
            frames = (ref, old) if case == "same" or (case == "lag1" and k == 1.0) else (extra, new)
            tag = "chart" if case == "chart" else "main" if frames[0] is ref else "feedback"
            for window in ("Q3", "Q4", "Dec"):
                a, b = WINDOWS[window]
                df = frames[0]
                expectation = df[
                    (df.rule == "v3") & (df.policy == pol) & (df.case == tag) & (df.window == window)
                ].iloc[0]
                xs = book(pools[k][case], a, b)
                stats = numbers(xs, m, a, b)
                for key in ("n", "pending", "cum", "mdd", "cost10", "cost25", "worst", "win"):
                    np.testing.assert_allclose(stats[key], expectation[key], atol=1e-10, rtol=0)
                hist = frames[1]
                hist = hist[(hist.policy == pol) & (hist.window == window)]
                if tag != "main":
                    hist = hist[hist.case == tag].rename(
                        columns={"entry": "entry_kst", "exit": "exit_kst"}
                    )
                assert [kst(row.entry) for row in xs] == hist.entry_kst.tolist()
                assert [kst(row.exit) if row.exit <= b else "" for row in xs] == hist.exit_kst.fillna(
                    ""
                ).tolist()
                np.testing.assert_allclose([row.ret(m, b) for row in xs], hist.ret, rtol=0, atol=1e-10)
                total += 1
    return total


def prepare():
    checks = {"hash": lock()}
    print(checks, flush=True)
    m, x = full("SOXS"), full("SOXX")
    checks["atr"] = lab.volatility(m)
    pools = {}
    for k in GRID:
        original = pools[1.0]["chart"] if pools else None
        pools[k] = replay(m, x, k, original=original)
        for w in ("Q3", "Q4", "Dec", "H2"):
            a, b = WINDOWS[w]
            deals = book(pools[k]["lag1"], a, b)
            v = numbers(deals, m, a, b)
            print(
                f"{k:g} {w}",
                len(deals),
                *(f"{v[j]:+.3%}" for j in ("cum", "mdd", "worst", "win")),
                flush=True,
            )
    checks["prior_matches"] = match(m, pools)
    print("prior matches", checks["prior_matches"], flush=True)
    return m, x, pools, checks


def prefix(tape, end):
    # Retain the exchange calendar but remove all minute, signal, and price data after the cutoff.
    out = copy(tape)
    n = int(tape.t.searchsorted(end))
    out.n = n
    for key, arr in vars(tape).items():
        if isinstance(arr, np.ndarray) and len(arr) == tape.n:
            setattr(out, key, arr[:n])
    out.dates = tape.dates[tape.dates <= end]
    out.available = tape.available[tape.available < n]
    assert out.ends.max() <= end
    return out


def select(m, x, pools):
    records = []
    picks = {"guarded": [], "return": []}
    for end in (OCT, MONTHS[4], DEC):
        m0, x0 = prefix(m, end), prefix(x, end)
        lab.volatility(m0)
        # The reused bar builder starts April 1. Pre-warmup tape rows have no defined rank.
        active = m0.t >= JUL
        np.testing.assert_array_equal(m0.rank[active], m.rank[: m0.n][active])
        np.testing.assert_array_equal(m0.atr[active], m.atr[: m0.n][active])
        truncated = {k: replay(m0, x0, k, end, only_main=True)["lag1"] for k in GRID}
        for start in [JUL, MONTHS[1]] if end == OCT else [MONTHS[MONTHS.index(end) - 2]]:
            baseline = book(truncated[1.0], start, end)
            stats0 = numbers(baseline, m0, start, end)
            gate, highest = 1.0, 1.0
            best, top = stats0["cum"], stats0["cum"]
            for k in GRID:
                live = book(truncated[k], start, end)
                long = book(pools[k]["lag1"], start, end)
                assert [v.entry for v in live] == [v.entry for v in long]
                assert [min(v.exit, end) for v in live] == [min(v.exit, end) for v in long]
                a, b = numbers(live, m0, start, end), numbers(long, m, start, end)
                for key in ("n", "pending", "cum", "mdd"):
                    np.testing.assert_allclose(a[key], b[key], rtol=0, atol=1e-11)
                different = lab.changed(baseline, live, m0, end)
                qualifies = (
                    different >= 5
                    and a["mdd"] >= stats0["mdd"] - 1e-11
                    and a["cum"] > stats0["cum"] + 1e-11
                )
                if qualifies and a["cum"] > best + 1e-11:
                    gate, best = k, a["cum"]
                if a["cum"] > top + 1e-11:
                    highest, top = k, a["cum"]
                records.append(
                    dict(
                        start_kst=kst(start),
                        end_kst=kst(end),
                        k=k,
                        changed=different,
                        eligible=qualifies or k == 1,
                        **a,
                    )
                )
            picks["guarded"].append(gate)
            picks["return"].append(highest)
    assert len(records) == 16
    save("training", records)
    results = []
    for how, (fixed, *monthly) in picks.items():

        def current(t):
            return monthly[0] if t < MONTHS[4] else monthly[1] if t < DEC else monthly[2]

        for name, entries in [
            ("fixed", pools[fixed]["lag1"]),
            ("rolling", replay(m, x, current, only_main=True)["lag1"]),
        ]:
            for window in ("Q4", "Oct", "Nov", "Dec"):
                a, b = WINDOWS[window]
                trades = book(entries, a, b)
                v = numbers(trades, m, a, b)
                ref = numbers(book(pools[1.0]["lag1"], a, b), m, a, b)
                results.append(
                    dict(
                        criterion=how,
                        selection=name,
                        period=window,
                        chosen=fixed if name == "fixed" else "/".join(str(k) for k in monthly),
                        delta=v["cum"] - ref["cum"],
                        **v,
                    )
                )
    save("forward", results)
    print("Q3 / rolling", picks, flush=True)
    return picks


def audit(m, trades, k):
    # Scalar chronological check of the independently scheduled protection levels.
    for tr in trades:
        i = int(m.t.searchsorted(tr.entry))
        mult = k if m.rank[i] >= 0.5 else 1.0
        deadline = int(m.closes[m.closes.searchsorted(tr.entry, "right") + 1])
        stage = 0
        for j in range(i + 1, min(m.n, int(m.t.searchsorted(deadline)))):
            t = int(m.t[j])
            if m.ok[j] and base.tradable(t):
                age = (t - tr.entry) // MIN
                stage = 2 if age >= 480 else 1 if age >= 180 else 0
            line = tr.paid * (1 - (0.08, 0.06, 0.04)[stage] * mult)
            tp = tr.paid * 1.02
            if m.l[j] <= line and m.o[j] < tp * 1.0002:
                reason, price, when = "stop", min(line, m.o[j]), int(m.ends[j])
                break
            if m.h[j] >= tp * 1.0002:
                reason, price, when = "target", tp, int(m.ends[j])
                break
        else:
            if deadline >= LAST:
                reason, price, when = "open", np.nan, base.INF
            else:
                reason, price, when = "close", m.auction_px(deadline), deadline
        assert (reason, when) == (tr.why, tr.exit)
        np.testing.assert_allclose(price, tr.sold, rtol=0, atol=1e-10)
    return len(trades)


def evaluate(m, pools):
    rows, ledger, pairs, daily = [], [], [], []
    cal = base.read(base.AST / "xnys.csv").iloc[:, 0]
    stats = {}
    for w, (a, b) in WINDOWS.items():
        dates = [d for d in cal if a < pd.Timestamp(d + " 20:00", tz=ET).value <= b]
        times = np.array([pd.Timestamp(d + " 20:00", tz=ET).value for d in dates])
        panel = {}
        for case in CASES:
            reference = book(pools[1.0][case], a, b)
            for k in GRID:
                xs = book(pools[k][case], a, b)
                info = numbers(xs, m, a, b)
                nav = lab.path(m, xs, a, b)
                np.testing.assert_allclose(
                    (nav / np.maximum.accumulate(nav) - 1).min(), info["mdd"], atol=1e-10
                )
                np.testing.assert_allclose(nav[-1] - 1, info["cum"], atol=1e-10)
                values = nav[(times - a) // MIN]
                values[-1] = nav[-1]
                ret = values / np.r_[1.0, values[:-1]] - 1
                panel[f"{case}_{k:g}"] = ret
                ref = panel[f"{case}_1"]
                impacts = lab.path_stats(ret, dates, ref)
                days = pd.DataFrame({"day": pd.to_datetime(dates), "alt": ret, "base": ref})
                byweek = days.groupby(days.day.dt.to_period("W-SUN"))[["alt", "base"]].apply(
                    lambda v: (1 + v).prod()
                )
                minus_week = (1 + ret).prod() / byweek.alt - (1 + ref).prod() / byweek.base
                rows.append(
                    dict(
                        window=w,
                        case=case,
                        k=k,
                        changed=lab.changed(reference, xs, m, b),
                        high=sum(m.rank[m.t.searchsorted(t.entry)] >= 0.5 for t in xs),
                        stops=sum(t.exit <= b and t.why == "stop" for t in xs),
                        targets=sum(t.exit <= b and t.why == "target" for t in xs),
                        ties=sum(t.exit <= b and t.tie for t in xs),
                        min_week_removed=minus_week.min(),
                        max_week_removed=minus_week.max(),
                        **info,
                        **impacts,
                    )
                )
                if w in ("Q3", "Q4", "H2") and case in ("lag1", "chart"):
                    ledger.extend(dict(window=w, case=case, k=k, **lab.details(t, m, b)) for t in xs)
                if w in ("Q3", "Q4", "Dec") and case == "lag1" and k > 1:
                    pairs.extend(lab.pairing(m, reference, xs, b, "v3", k, w))
        if w in ("Q3", "Q4", "Dec", "H2"):
            frame = pd.DataFrame(panel, index=dates)
            frame.index.name = "date"
            daily.append(frame.reset_index().assign(window=w))
        if w in ("Q3", "Q4"):
            for title, data in (("main", frame.iloc[:, :4]), ("all", frame)):
                best = int((1.0 + data).prod().to_numpy().argmax())
                n = base.overfit.effective_trials(data)
                pbo = base.overfit.cscv_pbo(data)
                info = dict(
                    best=data.columns[best],
                    effective=n,
                    days=len(dates),
                    pbo=pbo["pbo"],
                    unique=len(data.T.round(10).drop_duplicates()),
                )
                info["line"] = (
                    base.overfit.report_line(data, chosen=best, generation=23)
                    if n > 1
                    else "유효 시행 1개로 DSR 산출 불가"
                )
                stats[w + "_" + title] = info
    save("results", rows)
    save("ledger", ledger)
    save("paired", pairs)
    save("daily", pd.concat(daily, ignore_index=True))
    return stats


def run():
    m, x, pools, state = prepare()
    state["scalar_checks"] = {str(k): audit(m, book(pools[k]["lag1"], JUL, LAST), k) for k in GRID}
    state["diagnostics"] = evaluate(m, pools)
    state["selection"] = select(m, x, pools)
    state["truncated_training_rows"] = 16
    (HERE / "checks.json").write_bytes(
        (
            json.dumps(state, ensure_ascii=False, indent=2, default=lambda v: v.item(), allow_nan=False)
            + "\n"
        ).encode()
    )


if __name__ == "__main__":
    run()
