"""사전 설계 BRIEF.md에 따른 주도권 회복 관찰. 시세와 결과를 분리한다."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
from data.derived.analysis.sector_etf_20261231 import collect, study
from data.derived.analysis.sector_etf_20261231.rebound import analyze as previous
from gbrc import manifest

HERE = Path(__file__).resolve().parent
START, END = study.START, "2026-12-31"
PERIODS = {
    "7월 이후": (START, END),
    "3분기": (START, "2026-09-30"),
    "4분기": ("2026-10-01", END),
    "11월 이후": ("2026-11-01", END),
}
RULES = ("start", "price", "ratio", "both", "hold")
EPS = 1e-12


def load():
    tag = manifest.sha12(manifest.verify(HERE / "inputs_manifest.json"))
    cat = pd.read_csv(HERE.parent / "catalog.csv", keep_default_na=False)

    def prices(file):
        return pd.read_csv(file, index_col="date", float_precision="round_trip")

    def extend(data, extra):
        if list(extra.index) != list(data.index[-2:]) + [END]:
            raise ValueError("Last sessions differ")
        pd.testing.assert_frame_equal(data.iloc[-2:], extra.iloc[:2], check_exact=True)
        return pd.concat([data, extra.tail(1)])

    px = extend(prices(HERE.parent / "closes.csv"), prices(HERE / "last.csv"))
    alt = extend(
        prices(HERE.parent / "checks/price/yahoo.csv")[["CIBR", "SOXX"]],
        prices(HERE / "pair_last.csv"),
    )
    collect.validate(cat, px, pd.DataFrame(), END)
    old = pd.read_csv(HERE.parent / "rebound/events.csv")
    return tag, cat, px, alt, old


def levels(board, panel, close):
    """테마는 하루별 중앙값을 연결한다. 관측이 적은 날의 고점은 쓰지 않는다."""
    if panel != "theme":
        return close.loc[:, sorted(board["members"])]
    daily = board["returns"][1].where(board["nums"][1] >= 3)
    return (1 + daily / 100).cumprod() * 100


def above(s, w=20):
    """현재 종가와 이전 w개 종가의 최댓값 간 거리. 양수일 때만 신고가."""
    peak = s.shift(1).rolling(w).max()
    return ((s / peak) - 1) * 100


def first_price(board, lv):
    """단기 순위 제약을 뺀 전수 확인. 가격 신고가 연속 구간의 첫날만."""
    trail = board["trails"][20, 3].leader
    gap = above(lv)
    start = gap.gt(EPS) & gap.shift().le(EPS)
    last = {}
    for i, j in zip(*np.nonzero(start.to_numpy())):
        if i < 60:
            continue
        day, key, base = lv.index[i], lv.columns[j], trail.iat[i]
        past = trail.iloc[i - 60 : i]
        if (
            pd.isna(base)
            or base == key
            or key not in past.values
            or i - last.get(key, -5) < 5
            or pd.isna(board["ranks"][20].at[day, key])
        ):
            continue
        last[key] = i
        if day < START:
            continue
        if past.isna().any():
            raise ValueError("Not enough previous leaders")
        yield int(i), key, base, past.index[past.eq(key)][-1]


def alt_trace(board, close, i, key):
    """비교용. 그날 기준 직전 21개 종가의 구성원을 고정하고 첫 종가를 1로 한다."""
    path = close.iloc[i - 20 : i + 1][board["members"][key]].dropna(axis=1)
    if path.shape[1] < 3:
        return np.full(21, np.nan)
    return path.div(path.iloc[0]).median(axis=1).to_numpy()


def gaps(a, b):
    if len(a) < 21 or not np.isfinite([a[-21:], b[-21:]]).all():
        return (np.nan, np.nan, np.nan)
    ratio = a / b

    def distance(values, n):
        return 100 * (values[-1] / max(values[-n - 1 : -1]) - 1)

    return distance(a, 20), distance(ratio, 20), distance(ratio, 10)


def decisions(p, q, current, horizon):
    """당일 종가까지 한 칸씩 본다. 확인된 복귀일은 예고에서 제외한다."""
    found = {"start": 0}
    candidates = []
    for step in range(horizon + 1):
        if current[step]:
            break
        i = 20 + step
        a, b, _ = gaps(p[: i + 1], q[: i + 1])
        if not np.isfinite([a, b]).all():
            raise ValueError("Missing relative history")
        if a > EPS:
            found.setdefault("price", step)
        if b > EPS:
            found.setdefault("ratio", step)
        if a > EPS and b > EPS:
            found.setdefault("both", step)
            candidates.append((step, p[i] / (1 + a / 100), (p[i] / q[i]) / (1 + b / 100)))
        candidates = [
            (d, h, r)
            for d, h, r in candidates
            if p[i] > h * (1 + EPS) and p[i] / q[i] > r * (1 + EPS)
        ]
        if any(step - d >= 2 for d, _, _ in candidates):
            found.setdefault("hold", step)
    return found


def outcome(board, ix, i, key, base, wait):
    """기다린 수익과 확인일 다음부터 관찰한 수익을 분리한다."""
    j = i + wait
    if wait == 0:
        skipped = 0.0
    else:
        skipped = float((board["level"][key].iat[j] / board["level"][key].iat[i] - 1) * 100)
    result = dict(delay=wait, seen=ix[j], waited=skipped)
    if j + 5 < len(ix):
        day = ix[j + 5]
        a, b = board["returns"][5].loc[day, [key, base]]
        if not np.isfinite([a, b]).all():
            raise ValueError((key, base, day))
        result.update(
            end5=day,
            r5=a,
            base5=b,
            gap5=a - b,
            beat=int(a > b),
            success=int(a > 0 and a > b),
            fail=int(a < 0 and a < b),
        )
    return result


def evaluate(board, panel, close, sample, event):
    i, key, base, prior = event
    ix = close.index
    lv = board["level"]
    cap = min(5 if sample == "screen" else 0, len(ix) - 1 - i)
    p = lv[key].to_numpy()[i - 20 : i + cap + 1]
    q = lv[base].to_numpy()[i - 20 : i + cap + 1]
    tr = board["trails"][20, 3].leader
    current = tr.iloc[i : i + cap + 1].eq(key).tolist()
    assert not current[0]
    marks = decisions(p, q, current, cap)
    first = dict(
        panel=panel,
        sample=sample,
        day=ix[i],
        id=key,
        name=board["names"][key],
        base=base,
        base_name=board["names"][base],
        last_lead=prior,
        first5rank=board["ranks"][5].at[ix[i], key],
        first20rank=board["ranks"][20].at[ix[i], key],
    )
    first["p0"], first["rs0"], _ = gaps(p[:21], q[:21])
    ready = i + (10 if sample == "screen" else 5)
    first["complete5"] = ix[ready] if ready < len(ix) else ""
    first["complete20"] = ""
    first["return_day"] = ""
    if i + 20 < len(ix):
        next_lead = tr.iloc[i + 1 : i + 21]
        hits = next_lead.index[next_lead.eq(key)]
        first.update(
            complete20=ix[i + 20],
            led=int(len(hits) > 0),
            return_day=hits[0] if len(hits) > 0 else "",
        )
    for rule, step in marks.items():
        info = outcome(board, ix, i, key, base, step)
        pa, ra, short = gaps(p[: 21 + step], q[: 21 + step])
        info.update(p_gap=pa, rs_gap=ra)
        if rule == "price":
            first["rs10"] = short
            if panel == "theme":
                idx = i + step
                first["alt_p"], first["alt_rs"], _ = gaps(
                    alt_trace(board, close, idx, key), alt_trace(board, close, idx, base)
                )
        first.update({rule + "_" + k: v for k, v in info.items()})
    return first


def check_prior(data, old):
    legacy = old.loc[old.former].reset_index(drop=True)
    new = data[(data["sample"] == "screen") & (data.day <= study.SNAPSHOT)].reset_index(drop=True)
    for a, b in (
        ("day", "date"),
        ("id", "id"),
        ("panel", "panel"),
        ("base", "leader"),
        ("last_lead", "last_lead"),
    ):
        if not new[a].equals(legacy[b]):
            raise ValueError("Earlier signal mismatch: " + a)
    for a, b in (("start_r5", "fwd5"), ("start_gap5", "diff"), ("led", "led20")):
        sel = legacy[b].notna()
        np.testing.assert_allclose(new.loc[sel, a], legacy.loc[sel, b], atol=1e-6, rtol=1e-7)


def make_data(cat, close):
    book, indiv = study.boards(cat, close)
    records = []
    for panel, b in book.items():
        b["level"] = levels(b, panel, close)
        signals = (e for e in previous.starts(b, indiv[5].SPY) if e[3])
        for kind, seq in (("screen", signals), ("all", first_price(b, b["level"]))):
            records.extend(evaluate(b, panel, close, kind, e) for e in seq)
    df = pd.DataFrame.from_records(records)
    for rule in RULES:
        for metric in (
            "seen",
            "delay",
            "end5",
            "gap5",
            "waited",
            "r5",
            "base5",
            "beat",
            "success",
            "fail",
            "p_gap",
            "rs_gap",
        ):
            field = rule + "_" + metric
            if field not in df:
                df[field] = np.nan
    return book, df


def subgroups(frame):
    price = frame.price_seen.notna()
    s = frame["sample"].iat[0]
    yield "first_price", "price_only", "price", price & (frame.price_rs_gap <= EPS)
    yield "first_price", "same_day", "price", price & (frame.price_rs_gap > EPS)
    if s == "screen":
        for rule in RULES:
            yield "watch", rule, rule, frame[rule + "_seen"].notna()
        for pc, rs, code in (
            (1, 1, "same_day"),
            (1, 0, "price_only"),
            (0, 1, "ratio_only"),
            (0, 0, "neither"),
        ):
            yield "initial", code, "start", ((frame.p0 > EPS) == pc) & ((frame.rs0 > EPS) == rs)
    for col, flags in (("rs10", price), ("alt_rs", price & (frame.alt_p > EPS))):
        if col == "alt_rs" and frame.panel.iat[0] != "theme":
            continue
        yield col, "price_only", "price", flags & (frame[col] <= EPS)
        yield col, "same_day", "price", flags & (frame[col] > EPS)


def counts(part, rule, flag, start, end, initial=False):
    # 5일은 확인 후부터, 20일 내 주도권 복귀는 첫 포착일부터 본다.
    date_ok = part.day.between(start, end)

    def complete(col):
        return date_ok & part[col].fillna("").between(start, end)

    f5 = complete("start_end5" if initial else "complete5")
    f20 = complete("complete20")
    z = part.loc[f5 & flag]
    y = part.loc[f20 & flag]
    base = part.loc[f20]
    after = rule + "_"
    returns = y[y.led == 1]
    misses = base[(base.led == 1) & ~flag.reindex(base.index)]
    return dict(
        available5=int(f5.sum()),
        n5=len(z),
        beat5=int(z[after + "beat"].sum()),
        up_win5=int(z[after + "success"].sum()),
        down_lose5=int(z[after + "fail"].sum()),
        avg5=z[after + "r5"].mean(),
        avg_gap5=z[after + "gap5"].mean(),
        med_gap5=z[after + "gap5"].median(),
        avg_delay=z[after + "delay"].mean(),
        avg_wait_return=z[after + "waited"].mean(),
        available20=len(base),
        n20=len(y),
        true20=len(returns),
        false20=len(y) - len(returns),
        miss20=len(misses),
        distinct_return_days=returns.return_day.nunique(),
        eligible_return_days=base.loc[base.led == 1, "return_day"].nunique(),
        different_winners=returns.id.nunique(),
        events=int(date_ok.sum()),
    )


def aggregate(df):
    rows = []
    for (panel, kind), g in df.groupby(["panel", "sample"]):
        for method, rule, prefix, mark in subgroups(g):
            for name, (start, end) in PERIODS.items():
                rows.append(
                    dict(
                        panel=panel,
                        sample=kind,
                        period=name,
                        method=method,
                        rule=rule,
                        **counts(g, prefix, mark, start, end, initial=method == "initial"),
                    )
                )
    return pd.DataFrame(rows)


def walk(df):
    rows = []
    for panel, g in df.loc[df["sample"] == "all"].groupby("panel"):
        for month in range(9, 13):
            first = pd.Timestamp(2026, month, 1)
            a, b, c, d = [
                v.date().isoformat()
                for v in [
                    first - pd.DateOffset(months=2),
                    first - pd.Timedelta(days=1),
                    first,
                    first + pd.offsets.MonthEnd(0),
                ]
            ]
            fit = g[g.day.between(a, b) & g.complete5.between(a, b)]
            after = g[g.day.between(c, d) & g.complete5.between(c, d)]
            dual = fit.loc[fit.price_rs_gap > EPS, "price_success"]
            single = fit.loc[fit.price_rs_gap <= EPS, "price_success"]
            do_dual = bool(len(dual) and len(single) and dual.mean() > single.mean())
            for approach in ("all", "dual", "rolling"):
                gated = approach == "dual" or (approach == "rolling" and do_dual)
                passed = after[after.price_rs_gap > EPS] if gated else after
                rows.append(
                    dict(
                        panel=panel,
                        month=month,
                        train_start=a,
                        train_end=b,
                        start=c,
                        end=d,
                        fit_both=len(dual),
                        fit_both_good=int(dual.sum()),
                        fit_price=len(single),
                        fit_price_good=int(single.sum()),
                        test=len(after),
                        policy=approach,
                        chosen="dual" if gated else "all",
                        included=len(passed),
                        up_win5=int(passed.price_success.sum()),
                        lost_good=int(after.price_success.sum() - passed.price_success.sum()),
                        avoided_bad=int(
                            (len(after) - after.price_success.sum())
                            - (len(passed) - passed.price_success.sum())
                        ),
                        mean_gap=passed.price_gap5.mean(),
                        sum_gap=passed.price_gap5.sum(),
                    )
                )
    return pd.DataFrame(rows)


def pair(px, alt):
    def both(p):
        tracks = []
        for a, b in (("SOXX", "CIBR"), ("CIBR", "SOXX")):
            r = p[a] / p[b]
            t = (
                pd.DataFrame(
                    dict(
                        first=a,
                        second=b,
                        price=p[a],
                        other=p[b],
                        rs=r,
                        gap=above(p[a]),
                        rs_gap=above(r),
                        return5=p[a].pct_change(5, fill_method=None) * 100,
                        base5=p[b].pct_change(5, fill_method=None) * 100,
                    )
                )
                .loc[START:]
                .copy()
            )
            t["next5"] = t.return5.shift(-5)
            t["next_base5"] = t.base5.shift(-5)
            tracks.append(t.reset_index())
        return pd.concat(tracks, ignore_index=True)

    one, two = both(px), both(alt)
    pd.testing.assert_frame_equal(
        one[["first", "second", "date"]], two[["first", "second", "date"]]
    )
    compare = ["gap", "rs_gap", "return5", "base5"]
    dev = (one[compare] - two[compare]).abs()
    if dev.isna().any().any() or dev.max().max() > 0.05:
        raise ValueError("Check Yahoo Finance and SIP prices")
    print("SOXX/CIBR independent max diff, pp", dev.max().max())
    print(
        "High classification differences",
        (one[["gap", "rs_gap"]].gt(EPS) != two[["gap", "rs_gap"]].gt(EPS)).sum().to_dict(),
    )
    return one


def run():
    tag, cat, px, alt, old = load()
    book, df = make_data(cat, px)
    check_prior(df, old)
    print(tag, df.groupby(["panel", "sample"]).size().to_dict())
    stat = aggregate(df)
    roll = walk(df)
    return tag, px, book, {"events": df, "summary": stat, "walk": roll, "pair": pair(px, alt)}


def main():
    tag, _, _, output = run()
    for name, tab in output.items():
        tab.to_csv(HERE / (name + ".csv"), index=False, lineterminator="\n", float_format="%.10g")
    stat = output["summary"]
    print(tag)
    print(
        stat[(stat.panel == "theme") & (stat.period == "7월 이후")].round(3).to_string(index=False)
    )


if __name__ == "__main__":
    main()
