"""회전 연구 후속. 관찰일 정보와 뒤에만 알 수 있는 판정을 나눠 계산한다."""

from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
from data.derived.analysis.sector_etf_20261231 import study
from data.derived.analysis.sector_etf_20261231.rebound import analyze as rebounds
from data.derived.analysis.sector_etf_20261231.relative_high import analyze as prev
from data.derived.analysis.sector_etf_20261231.early_return import collect_extra as src
from gbrc import manifest

HERE = src.HERE
PERIODS = prev.PERIODS
RULES = (
    "near",
    "base",
    "drift",
    "high",
    "steady",
    "weak",
    "main",
    "switch",
    "spread",
    "rest",
    "active",
)
CORE = ("near", "base", "main", "switch")
CHOICES = ("base", "main", "switch")
HORIZON = 12
START = prev.START
END = prev.END
EPS = 1e-10


def load():
    meta = manifest.verify(src.META)
    if meta["combined_sha256"] != manifest.build(src.inputs())["combined_sha256"]:
        raise ValueError("입력 경로 또는 해시가 바뀜")
    _, cat, px, _, _ = prev.load()

    def table(name):
        data = pd.read_csv(HERE / name, index_col="date", float_precision="round_trip")
        if (
            not data.index.equals(px.loc["2026-05-01":].index)
            or not data.columns.isin(px.columns).all()
        ):
            raise ValueError("시세의 종목 또는 관찰일 불일치")
        if ((data <= 0) | np.isinf(data)).any().any():
            raise ValueError("유효하지 않은 가격 또는 거래대금")
        return data.reindex_like(px)

    return manifest.sha12(meta), cat, px, table(src.EXTRA[0]), table(src.EXTRA[1])


def thin_list(cat, px):
    """상반기의 수익으로 판단하지 않고 6월 말의 최근 60일 유사도만 사용한다."""
    early = px.loc[:"2026-06-30"]
    records = []
    for key, g in cat[cat.kind == "theme"].groupby("key"):
        series = early[g.ticker.tolist()]
        ready = series.iloc[-21:].notna().all()
        age = series.notna().sum()
        # 같은 기간에 관찰한 가격이 부족한 쌍을 억지로 합치지 않는다.
        correlations = series.pct_change(fill_method=None).tail(60).corr(min_periods=40)
        keep = []
        for t in sorted(series.columns, key=lambda x: (-age[x], x)):
            match = ""
            if ready[t]:
                match = next((a for a in keep if correlations.at[t, a] >= 0.98), "")
                if not match:
                    keep.append(t)
            records.append(
                dict(
                    id=key,
                    ticker=t,
                    ready=bool(ready[t]),
                    kept=t in keep,
                    similar=match,
                    corr=correlations.at[t, match] if match else np.nan,
                )
            )
    audit = pd.DataFrame(records)
    # 대업종·세부산업 대표를 겸하는 상품은 해당 별도 표에서 재사용할 수 있게 둔다.
    copy = cat.copy()
    copy.loc[copy.ticker.isin(audit.loc[~audit.kept, "ticker"]), "kind"] = "omitted"
    return copy, audit


def window(px, n):
    return px.pct_change(n, fill_method=None).mul(100).where(px.rolling(n + 1).count() == n + 1)


def beta60(day):
    """D-69부터 D-10까지. 수익률 60개가 모두 있어야 한다."""
    b = day.rolling(60).cov(day.SPY).div(day.SPY.rolling(60).var().replace(0, np.nan), axis=0)
    return b.shift(10)


def days_ex_best(day, spy):
    """테마 내 일간 중앙값 중 가장 센 하루와 같은 날의 SPY를 모두 제외."""
    a = day.to_numpy()
    s = spy.to_numpy()
    out = np.full(a.shape, np.nan)
    starts = np.full(a.shape, np.nan)
    best = np.full(a.shape, np.nan)
    for i in range(4, len(day)):
        u = a[i - 4 : i + 1]
        valid = np.isfinite(u).all(axis=0)
        if not valid.any() or not np.isfinite(s[i - 4 : i + 1]).all():
            continue
        m = u[:, valid]
        j = m.argmax(axis=0)
        mask = np.arange(5)[:, None] != j
        out[i, valid] = (np.where(mask, 1 + m / 100, 1).prod(axis=0) - 1) * 100
        starts[i, valid] = (
            np.where(mask, 1 + s[i - 4 : i + 1, None] / 100, 1).prod(axis=0) - 1
        ) * 100
        best[i, valid] = m.max(axis=0)
    return tuple(pd.DataFrame(v, index=day.index, columns=day.columns) for v in (out, starts, best))


def grouping(board, kind):
    ids = pd.Series({t: k for k, v in board["members"].items() for t in v})
    minimum = 3 if kind == "theme" else 1

    def group(table, mode="median", nmin=None):
        data = table.loc[:, ids.index].T.groupby(ids, sort=True)
        count = data.count().T
        if mode == "count":
            return count
        values = data.median().T if mode == "median" else data.mean().T
        return values.where(count.ge(minimum if nmin is None else nmin))

    return group


def day_fields(px, turnover, ind):
    valid = ind[20].notna()
    now = ind[5]
    # 25일 거래대금은 D-1에 종료. 뒤의 정정이나 밤 거래량이 D 신호에 들어가지 않는다.
    latest = turnover.shift(1).rolling(5).mean()
    before = turnover.shift(6).rolling(20).mean()
    pulse = latest.div(before.where(before > 0))
    b = beta60(ind[1])

    def residual(ret):
        return (ret - b.mul(ret.SPY, axis=0)).where(valid)

    fields = dict(
        beta=b.where(valid),
        res5=residual(now),
        older5=residual(now.shift(5)),
        broad=((now.gt(now.SPY, axis=0)) & now.gt(0)).astype(float).where(valid),
        money=(pulse > 1).astype(float).where(valid & pulse.notna()),
        volume_ratio=pulse.where(valid),
        valid=valid,
    )
    for j in range(1, 6):
        fields["flat" + str(j)] = window(px, 20 - j).where(valid)
    # 5일 전, 시작점만 교체, 당일. 세 숫자 모두 26개 종가가 있는 동일 모집단.
    common = px.rolling(26).count().eq(26)
    fields.update(
        common_early=ind[20].shift(5).where(common),
        common_step=window(px, 15).shift(5).where(common),
        common_now=ind[20].where(common),
    )
    return fields


def signals(kind, b, px, ind, fields):
    """결과 열을 절대 참조하지 않는 종가의 관찰값."""
    group = grouping(b, kind)
    rank = b["ranks"][20]
    r = b["returns"]
    r5 = r[5].where(b["ranks"][5].notna())
    r20 = r[20].where(rank.notna())
    level = prev.levels(b, kind, px)
    spread = {
        n: group(fields[n])
        for n in (
            "res5",
            "older5",
            "volume_ratio",
            "beta",
            "common_early",
            "common_step",
            "common_now",
        )
    }
    trend = spread["common_now"] - spread["common_step"]
    drop = spread["common_step"] - spread["common_early"]
    flat = [study.ranking(group(fields["flat" + str(k)])) for k in range(1, 6)]
    left, right, best = days_ex_best(
        r[1].where(b["nums"][1].ge(3 if kind == "theme" else 1)), ind[1].SPY
    )
    names = rank.columns
    ix = px.index
    leader = b["trails"][20, 3].leader
    current = b["trails"][20, 3].raw
    displayed = list(ix[ix >= START])
    effective = pd.DataFrame(False, index=ix, columns=names)
    for i, key, _, _ in rebounds.starts(b, ind[5].SPY):
        effective.at[ix[i], key] = True
    # 사후 주도권 교체가 아니라 D 직전 60일 동안의 선두 여부.
    happened = pd.DataFrame(
        {k: leader.eq(k).shift(1, fill_value=False).rolling(60).max().eq(1) for k in names}
    )
    last = leader.shift(1)
    # 일별·테마별 수익률을 먼저 정리한 다음 선택한다.
    vals = dict(
        n_etf=b["nums"][20],
        n_beta=group(fields["res5"], "count"),
        n_turn=group(fields["money"], "count"),
        rank=rank,
        rank5=b["ranks"][5],
        r5past=r5,
        r20past=r20,
        rank_before=rank.shift(5),
        old=happened,
        first=rank.eq(1) & rank.shift(1).ne(1),
        fast=effective,
        price_gap=prev.above(level),
        old_roll=drop,
        recent=trend,
        composition=r20 - r20.shift(5) - drop - trend,
        participation=group(fields["broad"], "mean"),
        active_share=group(fields["money"], "mean"),
        ex_best=left,
        spy_ex=right,
        big_day=best,
        **spread,
    )
    for k, f in enumerate(flat):
        vals["project" + str(k + 1)] = f
    vals["r15"] = group(fields["flat5"])
    flat1 = (
        pd.concat([(v == 1).astype(int) for v in flat], axis=0).groupby(level=0).max().astype(bool)
    )
    vals["flat_confirm"] = flat[0].eq(1) & flat[1].eq(1)
    vals["drift"] = flat1
    # 같은 표 안에서 순위가 정의된 모든 대상의 두 주간 순위 상관.
    pair = r5.where(r5.shift(5).notna())
    pair2 = r5.shift(5).where(r5.notna())
    rho = pair.rank(axis=1).corrwith(pair2.rank(axis=1), axis=1)
    records = []
    arrays = {k: v.loc[displayed, names].to_numpy() for k, v in vals.items()}
    for n, d in enumerate(displayed):
        base = leader.at[d]
        if pd.isna(base) or pd.isna(last.at[d]):
            raise ValueError("확인 선두 없음")
        j = names.get_loc(base)
        ref = arrays["res5"][n, j]
        for c in np.flatnonzero(np.isfinite(arrays["rank"][n])):
            key = names[c]
            if key == base:
                continue
            v = {k: arr[n, c] for k, arr in arrays.items()}
            v.update(
                panel=kind,
                day=d,
                id=key,
                name=b["names"][key],
                base_id=base,
                base_name=b["names"][base],
                base_res=ref,
                base_r5=arrays["r5past"][n, j],
                base_rank=arrays["rank"][n, j],
                top_id=current.at[d],
                market_rho=rho.at[d],
                spy5past=ind[5].at[d, "SPY"],
            )
            records.append(v)
    events = pd.DataFrame(records)
    events["pool"] = np.where(events.old, "former", "other")
    events["scope"] = events["rank"] > 1
    events["near"] = events["rank"].between(2, 3)
    events["base"] = events.project5 <= 3
    events["high"] = events.price_gap > EPS
    events["steady"] = (events.res5 > EPS) & (events.older5 > EPS)
    events["weak"] = events.base_res < -EPS
    events["main"] = events.base & events.steady
    events["switch"] = events.main & events.weak
    events["spread"] = events.base & (events.participation >= 2 / 3)
    events["rest"] = events.base & (events.ex_best > EPS) & (events.ex_best > events.spy_ex + EPS)
    events["active"] = events.base & (events.active_share > 0.5)
    return events


def targets(frame, kind, b, px, op, ind, fields):
    """미래 경로. 입력 지표 배열, 알림 채택과 분리한다."""
    group = grouping(b, kind)
    ix = px.index
    valid = fields["valid"]
    y = window(px, 10).shift(-11).where(valid)
    z = window(op, 10).shift(-11).where(valid)
    nxt = ind[5].shift(-5)
    before = group(nxt.where(valid))
    outcome = group(y)
    opening = group(z)
    med = outcome.median(axis=1)
    med_o = opening.median(axis=1)
    # 뒤에 결측이 생긴 테마가 있으면 독립적으로 표시한다.
    total = b["ranks"][20].notna().sum(axis=1)
    repriced = group((nxt - fields["beta"].mul(nxt.SPY, axis=0)).where(valid))
    ret = b["returns"][5].shift(-5)
    giveback = group(window(px, 10).shift(-5), nmin=1)
    tr = b["trails"][20, 3]
    ids = b["ranks"][20].columns
    stage = {
        k: v.loc[:, ids].to_numpy()
        for k, v in dict(
            fwd5=ret,
            round10=giveback,
            reset5=before,
            res_fwd5=repriced,
            future=outcome,
            opening=opening,
            raw_rank=b["ranks"][20],
        ).items()
    }
    spy5 = nxt.SPY.to_numpy()
    future = y.SPY.to_numpy()
    next_o = z.SPY.to_numpy()
    marks = tr.raw.to_numpy()
    leaders = tr.leader.to_numpy()
    count = group(y, "count")
    all_n = outcome.count(axis=1)
    out = []

    def date(i):
        return ix[i] if i < len(ix) else ""

    for row in frame.itertuples(index=False):
        i = ix.get_loc(row.day)
        key = row.id
        col = ids.get_loc(key)
        j = ids.get_loc(row.base_id)
        record = {
            "end5": date(i + 5),
            "end11": date(i + 11),
            "end12": date(i + 12),
            "end20": date(i + 20),
        }
        if i + 5 < len(ix):
            a = stage["fwd5"][i, col]
            base = stage["fwd5"][i, j]
            whole = stage["round10"][i, col]
            if np.isfinite([a, base, whole]).all():
                record.update(
                    r5=a,
                    base5=base,
                    spy5=spy5[i],
                    gap5=a - base,
                    up5=int(a > 0 and a > base),
                    fade=int(a < 0 and a < base),
                    gave=int(whole <= 0),
                    res_fwd5=stage["res_fwd5"][i, col],
                    fixed5=stage["reset5"][i, col],
                    fixed_base5=stage["reset5"][i, j],
                    rank_after5=stage["raw_rank"][i + 5, col],
                )
        if i + 2 < len(ix) and row.first:
            record.update(
                kept=int(leaders[i + 2] == key),
                confirm=date(i + 2) if leaders[i + 2] == key else "",
            )
        if i + 11 < len(ix):
            a = stage["future"][i, col]
            o = stage["opening"][i, col]
            record.update(
                n_after=count.iat[i, col],
                n_market=all_n.iat[i],
                n_start=total.iat[i],
                future=a,
                opening=o,
                spy10=future[i],
                spy_open=next_o[i],
                med10=med.iat[i],
                market_open=med_o.iat[i],
                excess=a - future[i],
                excess_open=o - next_o[i],
                vs_median=a - med.iat[i],
                base10=stage["future"][i, j],
            )
            if np.isfinite([a, future[i], med.iat[i]]).all():
                record["sustained"] = int(a > max(0, future[i], med.iat[i]))
            if np.isfinite([o, next_o[i], med_o.iat[i]]).all():
                record["open_success"] = int(o > max(0, next_o[i], med_o.iat[i]))
        if i + 12 < len(ix) and row.scope:
            hits = [
                u
                for u in range(i + 1, i + 11)
                if marks[u] == key and marks[u + 1] == key and marks[u + 2] == key
            ]
            first = hits[0] if hits else None
            record.update(
                reach=int(bool(hits)),
                first_day=date(first) if hits else "",
                recovery=date(first + 2) if hits else "",
                early=first - i if hits else np.nan,
            )
            if "sustained" in record:
                record["joint"] = record["reach"] * record["sustained"]
            if "open_success" in record:
                record["joint_open"] = record["reach"] * record["open_success"]
        if i + 20 < len(ix):
            hit = next((u for u in range(i + 1, i + 21) if leaders[u] == key), None)
            record.update(led20=int(hit is not None), back20=date(hit) if hit else "")
        out.append(record)
    return pd.concat([frame.reset_index(drop=True), pd.DataFrame(out)], axis=1)


def select(frame, ix, rules):
    """각 방법, 대상별로 이전 결정일부터 12거래일까지 중복을 막는다."""
    eligible = frame[frame.scope].sort_values(["day", "id"])
    clock = {d: i for i, d in enumerate(ix)}
    ids = []
    for rule in rules:
        last = {}
        for row in eligible.loc[eligible[rule], ["day", "id", "pool"]].itertuples():
            k = row.pool, row.id
            i = clock[row.day]
            if i - last.get(k, -100) <= HORIZON:
                continue
            last[k] = i
            ids.append(dict(rule=rule, key=row.Index))
    index = pd.DataFrame(ids, columns=["rule", "key"]).astype({"key": frame.index.dtype})
    alerts = index.join(frame, on="key", validate="many_to_one")
    # 같은 날짜와 이력에서 알림 수만큼 실제 15일 순위가 좋은 대상을 짝지음.
    alerts = alerts.sort_values(["rule", "day", "pool", "project5", "id"])
    alerts["slot"] = alerts.groupby(["rule", "day", "pool"]).cumcount()
    comp = eligible.sort_values(["day", "pool", "project5", "id"])[["day", "pool", "id"]].copy()
    comp["slot"] = comp.groupby(["day", "pool"]).cumcount()
    comp["paired_key"] = comp.index
    return alerts.merge(comp.drop(columns="id"), on=["day", "pool", "slot"], validate="many_to_one")


def join_pairs(chosen, full):
    """채택과 짝짓기를 마친 뒤에만 사후값을 붙인다."""
    values = full.columns.difference(chosen.columns)
    out = chosen.join(full[values], on="key", validate="many_to_one")
    metrics = [
        "id",
        "recovery",
        "reach",
        "sustained",
        "joint",
        "excess",
        "open_success",
        "joint_open",
        "future",
    ]
    return out.join(full[metrics].add_prefix("paired_"), on="paired_key", validate="many_to_one")


def history(data, kind):
    # 실제 교체일은 직전 60일에 한 번 이상 확인 선두였을 때만 센다.
    trail = data["trails"][20, 3]
    ix = trail.index
    rows = []
    for i in np.flatnonzero(trail.change.to_numpy()):
        if ix[i] < START:
            continue
        key = trail.leader.iat[i]
        if key not in trail.leader.iloc[i - 60 : i].values:
            continue
        rows.append(
            dict(
                panel=kind,
                day=ix[i],
                raw=ix[i - 2],
                id=key,
                name=data["names"][key],
                ref=trail.leader.iat[i - 1],
                start=ix[i - 12],
            )
        )
    return pd.DataFrame(rows)


def with_comparison(cat, px, op, turn, *, thin=False):
    if thin:
        cat, audit = thin_list(cat, px)
    boards, ind = study.boards(cat, px)
    fields = day_fields(px, turn, ind)
    tables = []
    chosen = []
    histories = []
    for kind, b in boards.items():
        if thin and kind != "theme":
            continue
        f = signals(kind, b, px, ind, fields)
        picks = select(f, px.index, CORE if thin else RULES)
        full = targets(f, kind, b, px, op, ind, fields)
        alerts = join_pairs(picks, full)
        if thin:
            alerts = alerts[alerts.old]
        tables.append(full)
        chosen.append(alerts)
        histories.append(history(b, kind))
    return tuple(pd.concat(v, ignore_index=True) for v in (tables, chosen, histories))


def reconcile(frame, history_frame):
    old = prev.HERE
    src = pd.read_csv(old / "events.csv")
    legacy = src[src["sample"] == "screen"]
    actual = frame[frame.fast & frame.old].sort_values(["panel", "day", "id"])
    a = actual.reset_index(drop=True)
    b = legacy.sort_values(["panel", "day", "id"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(a[["panel", "day", "id"]], b[["panel", "day", "id"]])
    for left, right in (("r5", "start_r5"), ("gap5", "start_gap5"), ("led20", "led")):
        np.testing.assert_allclose(a[left], b[right], rtol=1e-6, atol=1e-6, equal_nan=True)
    prior = pd.read_csv(old / "observations.csv")

    def check(actual, expected):
        cols = ["panel", "day", "id"]
        pd.testing.assert_frame_equal(
            actual[cols].sort_values(cols).reset_index(drop=True),
            expected[cols].sort_values(cols).reset_index(drop=True),
        )

    check(frame[frame.old & frame["first"]], prior[prior.new_top])
    check(history_frame, pd.read_csv(old / "recoveries.csv"))
    check(frame[frame.old & frame.scope], prior[~prior.top])
