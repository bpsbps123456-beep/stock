"""업종 간격과 상위 3개 교체율. 선행 지표와 사후 관측을 분리한다."""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from data.derived.analysis.sector_etf_20261231.collect import HERE, START, SNAPSHOT, read_study

WINDOWS = (5, 20, 60)
CONFIRMS = (1, 3, 5)
PERIODS = {
    "7월 이후": (START, SNAPSHOT),
    "3분기": (START, "2026-09-30"),
    "4분기": ("2026-10-01", SNAPSHOT),
    "11월 이후": ("2026-11-01", SNAPSHOT),
}
TITLES = {"sector": "대업종", "industry": "세부 산업", "theme": "테마"}


def calculate_returns(prices):
    """중간에 한 번이라도 가격이 없으면 해당 기간 비교에서 제외."""
    return {
        w: (100 * prices.pct_change(w, fill_method=None)).where(
            prices.rolling(w + 1, min_periods=w + 1).count().eq(w + 1)
        )
        for w in (1, *WINDOWS)
    }


def ranking(values):
    # 코드순으로 정렬한다. 부동소수점 오차 수준 동점은 같은 값으로 본다.
    return values.sort_index(axis=1).round(10).rank(axis=1, ascending=False, method="first")


def path(rank, n):
    """n일째부터 1위를 인정한다. 인정한 뒤 다른 1위가 n일을 채울 때만 교체한다."""
    raw = rank.eq(1).idxmax(axis=1).where(rank.eq(1).any(axis=1))
    count = raw.groupby(raw.ne(raw.shift()).cumsum()).cumcount() + 1
    leader = raw.where(count.ge(n)).ffill()
    prev = leader.shift()
    change = leader.notna() & prev.notna() & leader.ne(prev)
    age = leader.groupby(leader.ne(prev).cumsum()).cumcount().add(1).where(leader.notna())
    return pd.DataFrame(
        dict(leader=leader, prior=prev, change=change, age=age, raw=raw, streak=count)
    )


def boards(cat, prices):
    results = {}
    indiv = calculate_returns(prices)
    for key in TITLES:
        if key == "theme":
            chosen = cat[cat.kind.eq(key)].set_index("ticker")
            names = chosen.set_index("key").label.to_dict()
            constituents = chosen.groupby("key").groups
            symbols = sorted(names)
            members = {s: sorted(constituents[s]) for s in symbols}
        else:
            chosen = cat[cat[key].ne("")].set_index("ticker")
            names = chosen[key].to_dict()
            symbols = sorted(names)
            members = {s: [s] for s in symbols}
        returns, ranks, nums, winners, trails = {}, {}, {}, {}, {}
        for w, table in indiv.items():
            if key == "theme":
                df = table.loc[:, chosen.index]
                grouped = df.T.groupby(chosen.key)
                size = grouped.count().T
                # 소수 테마는 숫자만 보이고 순위에는 넣지 않는다.
                ret = grouped.median().T
                win = df.gt(table.SPY, axis=0).T.groupby(chosen.key).sum().T
                ordered = ranking(ret.where(size.ge(3)))
            else:
                ret = table.loc[:, symbols]
                size = ret.notna().astype(int)
                win = ret.gt(table.SPY, axis=0).astype(int)
                ordered = ranking(ret)
            returns[w], ranks[w], nums[w], winners[w] = ret, ordered, size, win
            if w in WINDOWS:
                for n in CONFIRMS:
                    trails[w, n] = path(ordered, n)
        results[key] = dict(
            names=names,
            members=members,
            returns=returns,
            ranks=ranks,
            nums=nums,
            winners=winners,
            trails=trails,
        )
    return results, indiv


def switches(steps, a, b):
    """계산창 안에서 첫 교체에는 간격이 없다. 현재 명칭과 지속 일수는 준비 기간도 쓴다."""
    part = steps.loc[a:b]
    pos = np.flatnonzero(part.change)
    diffs = np.diff(pos)
    summary = dict(
        days=len(part),
        changes=len(pos),
        gaps=len(diffs),
        median=np.median(diffs) if len(diffs) else None,
        low=min(diffs, default=None),
        high=max(diffs, default=None),
        average=np.mean(diffs) if len(diffs) else None,
        leader=part.leader.iloc[-1],
        age=int(part.age.iloc[-1]),
    )
    return summary, pos, diffs


def tops(board):
    ranks = board["ranks"][20]
    top = ranks.le(3)
    return top.loc[top.sum(axis=1).eq(3)]


def churn(top, a, b, h):
    """각 출발일 상위 3개에서 h일 후 몇 개가 교체됐나. 양 끝이 구간 안에 있어야 한다."""
    sample = top.loc[a:b]
    if len(sample) <= h:
        return dict(n=0, changed=0, rate=None, mean_out=None), []
    if not sample.sum(axis=1).eq(3).all():
        raise ValueError("상위 3개 누락")
    common = (sample.to_numpy()[:-h] & sample.to_numpy()[h:]).sum(axis=1)
    moves = 3 - common
    events = [(sample.index[i], sample.index[i + h], int(k)) for i, k in enumerate(moves)]
    return dict(
        n=len(moves),
        changed=int((moves >= 2).sum()),
        rate=float((moves >= 2).mean() * 100),
        mean_out=float(moves.mean()),
    ), events


def summarize(book):
    summary, changes, windows, outcomes, rolling = [], [], [], [], []
    for kind, board in book.items():
        top = tops(board)
        idx = board["ranks"][20].loc[START:].index
        if not top.loc[START:].index.equals(idx):
            raise ValueError("상위권을 측정할 수 없는 날짜")
        for period, (a, b) in PERIODS.items():
            for (w, n), data in board["trails"].items():
                row, pos, diffs = switches(data, a, b)
                summary.append(dict(panel=kind, period=period, window=w, consecutive=n, **row))
                if period != "7월 이후":
                    continue
                for i, (day, r) in enumerate(data.loc[a:b].iloc[pos].iterrows()):
                    changes.append(
                        dict(
                            panel=kind,
                            window=w,
                            consecutive=n,
                            date=day,
                            prior=r.prior,
                            leader=r.leader,
                            gap=diffs[i - 1] if i else None,
                            ret=board["returns"][w].loc[day, r.leader],
                        )
                    )
            for h in (5, 10, 20, 40):
                stat, events = churn(top, a, b, h)
                windows.append(dict(panel=kind, period=period, horizon=h, **stat))
                if period == "7월 이후":
                    outcomes.extend(
                        dict(panel=kind, horizon=h, start=t, end=u, replaced=m)
                        for t, u, m in events
                    )
        for month in range(9, 13):
            cut = pd.Period(f"2026-{month:02d}", freq="M")
            train = churn(
                top, str((cut - 2).start_time.date()), str((cut - 1).end_time.date()), 10
            )[0]
            test = churn(top, str(cut.start_time.date()), str(cut.end_time.date()), 10)[0]
            rolling.append(
                dict(
                    panel=kind,
                    month=month,
                    train_n=train["n"],
                    train_rate=train["rate"],
                    next_n=test["n"],
                    next_changed=test["changed"],
                    next_rate=test["rate"],
                )
            )
    return {
        file: pd.DataFrame(rows)
        for file, rows in (
            ("intervals", summary),
            ("changes", changes),
            ("turnover", windows),
            ("replacements", outcomes),
            ("rolling", rolling),
        )
    }


def dated_tables(book, indiv):
    frames = []
    for kind, board in book.items():
        ix = board["returns"][20].loc[START:].index
        columns = sorted(board["members"])
        items = pd.MultiIndex.from_product([ix, columns], names=["date", "id"]).to_frame(
            index=False
        )
        items["panel"] = kind
        items["name"] = items.id.map(board["names"])
        for w in (1, *WINDOWS):
            for field, code in (
                ("returns", "r"),
                ("ranks", "rank"),
                ("nums", "n"),
                ("winners", "above_spy"),
            ):
                items[f"{code}{w}"] = board[field][w].loc[ix, columns].to_numpy().ravel()
            items[f"spy{w}"] = items.date.map(indiv[w].SPY)
        for n in (1, 3, 5):
            items[f"leader{n}"] = items.date.map(board["trails"][20, n].leader)
        frames.append(items)
    return pd.concat(frames, ignore_index=True)


def compare(indiv):
    rows = []
    for a, b in (("CIBR", "SOXX"), ("HACK", "SOXX"), ("CIBR", "DRAM")):
        r = indiv[20]
        gap = r[a] - r[b]
        side = np.sign(gap)
        day_count = side.groupby(side.ne(side.shift()).cumsum()).cumcount() + 1
        for day in gap.loc[START:].index:
            rows.append(
                dict(
                    date=day,
                    first=a,
                    second=b,
                    first20=r.loc[day, a],
                    second20=r.loc[day, b],
                    gap=gap[day],
                    streak=day_count[day],
                    above=side[day] > 0,
                )
            )
    return pd.DataFrame(rows)


def main():
    cat, prices, flows, tag = read_study()
    book, indiv = boards(cat, prices)
    output = summarize(book)
    output["daily"] = dated_tables(book, indiv)
    output["pairs"] = compare(indiv)
    for name, frame in output.items():
        frame.to_csv(HERE / (name + ".csv"), index=False, float_format="%.8g", lineterminator="\n")
    print(tag, len(cat) - 2, "ETFs", len(prices.loc[START:]), "sessions")
    print(output["intervals"].query("window == 20 and consecutive == 3").to_string(index=False))
    print(
        output["turnover"].query("panel == 'sector' or period=='7월 이후'").to_string(index=False)
    )
    print(output["rolling"].to_string(index=False))


if __name__ == "__main__":
    main()
