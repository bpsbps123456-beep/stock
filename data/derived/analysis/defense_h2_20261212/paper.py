"""Manual, research-only forward observations. No broker, orders or schedule.

py -B .../paper.py             show the last immutable observation
py -B .../paper.py --record    after 20:30 ET and before the next regular open
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json

import numpy as np
import pandas as pd

from engine import Panel, HERE, run, stats
from scores import Liquid, pick, rank_order
from desk.config import market_calendar, latest_completed, NY
from desk.defensive_screener import fetch_sip_bars
from gbrc import manifest

RECORDS = HERE / "paper"
MODEL = "volume_large_63_cap2_keep35_v1"


def signal_window(now):
    prior = latest_completed(now)
    cal = market_calendar()
    nxt = cal.next_session(prior)
    ready = datetime.fromisoformat(prior+"T20:30:00").replace(tzinfo=NY)
    if now < ready or now >= cal.session_open(nxt):
        raise ValueError("미국 동부시간 장 마감일 20시 30분 이후부터 다음 정규장 개장 전만 기록합니다.")
    return prior, nxt.date().isoformat()


def validate_record(data):
    first = pd.Timestamp(data["created_utc"])
    before = market_calendar().session_open(data["session"])
    assert first < before and signal_window(first.to_pydatetime()) == (data["signal"], data["session"])
    assert data["model"] == MODEL
    assert data["research_only"] is True
    assert len(set(data["symbols"])) == len(data["symbols"]) == 7


def check_selection(data, folder, previous, p):
    """Bind even the last record to its locked ranks and to the preceding selection."""
    screen = pd.read_csv(folder/"features.csv", index_col="symbol")
    assert screen.index.equals(p.roster.index[p.large])
    assert screen["rank"].notna().equals(screen.eligible)
    assert int(screen.eligible.sum()) == data["eligible"]
    previous = previous if previous and previous["session"] == data["signal"] else None
    assert data["continued"] == bool(previous)
    held = [p.id[name] for name in previous["symbols"]] if previous else []
    ranks = -screen["rank"].reindex(p.roster.index).to_numpy(dtype=float)
    ids = pick(p, rank_order(ranks[None, :])[0], ranks, cap=2, held=held, retain=35)
    expected = sorted(p.tickers[list(ids)].tolist())
    if data["symbols"] != expected:
        raise ValueError(f"{data['session']}의 잠근 순위와 관찰 명단이 일치하지 않습니다.")


def read_history(root=RECORDS):
    records = []
    p = Panel()
    for folder in sorted(root.glob("????-??-??")):
        if not folder.is_dir():
            continue
        digest = manifest.sha12(manifest.verify(folder / "inputs_manifest.json"))
        data = json.loads((folder/"observation.json").read_text(encoding="utf-8"))
        assert digest == data["input"] and data["session"] == folder.name
        validate_record(data)
        check_selection(data, folder, records[-1] if records else None, p)
        records.append(data)
    return records


def collect(p, signal, now):
    """Append raw daily rows after the last locked observation. No changing prior signal data."""
    import yfinance as yf
    prev = p.days[-1]
    after = market_calendar().sessions_in_range(prev, signal)[1:].strftime("%Y-%m-%d").tolist()
    if not after:
        raise ValueError("이전 기록보다 늦은 관찰일만 추가합니다.")
    active = set(p.tickers[:p.n][p.large & np.isfinite(p.cl[-1, :p.n])])
    extra = {p.tickers[j] for m in (11, 12) for j in p.baskets["20s", m]}
    universe = sorted(active | extra | {"SOXX", "USMV"})
    # Request the closed session only, never the last live 15 minutes of SIP data.
    cutoff = datetime.fromisoformat(signal+"T20:00:00").replace(tzinfo=NY)
    if now < cutoff:
        raise ValueError("장 마감 후 확정된 가격만 쓸 수 있습니다.")
    pulled = [fetch_sip_bars(universe, prev, signal, cutoff, adjustment=a, batch_size=38, workers=4)
              for a in ("raw", "split", "split,spin-off")]
    fx = yf.Ticker("KRW=X").history(start=after[0], end=(pd.Timestamp(signal)+pd.Timedelta(days=1)).date().isoformat(),
                                     auto_adjust=False, actions=False)["Close"]
    fx = {ts.date().isoformat(): x for ts, x in fx.items()}
    rows = []
    for name in universe:
        raw, split, adj = (z.get(name, {}) for z in pulled)
        if prev not in raw:
            raise ValueError(f"{name} 직전 가격 조회 실패")
        if abs(raw[prev][1]/p.raw[-1, p.id[name]]-1) > .001:
            raise ValueError(f"{name} 직전 종가 정정 확인 필요")
        prior = prev
        for day in after:
            if day not in raw:
                raise ValueError(f"{day} {name} 거래 중단·티커 변경 확인 필요. 임의 제외하지 않습니다.")
            def ratio(z):
                if prior not in z or day not in z:
                    raise ValueError(f"{day} {name} 가격 조정 자료 누락")
                x = (raw[prior][1]/z[prior][1]) / (raw[day][1]/z[day][1])
                return 1. if abs(x-1) < .002 else x
            if not np.isfinite(fx.get(day, np.nan)):
                raise ValueError(f"{day} 원달러 환율 미확인")
            op, close, vol = raw[day]
            rows.append((day, name, op, close, vol, ratio(split), ratio(adj), fx[day]))
            prior = day
    return pd.DataFrame(rows, columns=["day", "symbol", "open", "close", "volume", "split", "factor", "fx"])


def extend(p, rows):
    """Apply only corporate actions actually effective by the new close."""
    for day, g in rows.groupby("day", sort=True):
        assert day == market_calendar().next_session(p.days[-1]).date().isoformat()
        g = g.drop(columns="day").set_index("symbol")
        assert g.index.is_unique and g.fx.nunique() == 1
        assert np.isfinite(g.to_numpy()).all() and (g.to_numpy() > 0).all()
        ids = [p.id[t] for t in g.index]
        p.op[:, ids] /= g.factor.to_numpy()
        p.cl[:, ids] /= g.factor.to_numpy()
        p.vol[:, ids] *= g.split.to_numpy()
        def extra(col):
            return g[col].reindex(p.tickers).to_numpy(dtype=float)
        p.op = np.vstack((p.op, extra("open")))
        p.cl = np.vstack((p.cl, extra("close")))
        p.raw = np.vstack((p.raw, extra("close")))
        p.vol = np.vstack((p.vol, extra("volume")))
        p.dollars = np.vstack((p.dollars, extra("close")*extra("volume")))
        p.days = p.days.append(pd.Index([day]))
        p.t += 1
        p.fx = np.r_[p.fx, g.fx.iloc[0]]
        p.fx_ret = np.r_[p.fx_ret, p.fx[-1]/p.fx[-2]-1]


def select(p, previous=()):
    liq = Liquid(p)
    score = liq.volume_scores()
    order = rank_order(score)[-1]
    ids = [p.id[t] for t in previous]
    selected = pick(p, order, score[-1], cap=2, held=ids, retain=35)
    raw = p.raw[-1, :p.n]
    features = pd.DataFrame({
        "symbol": p.roster.index, "close": raw, "median_dollars20": liq.med20[-1],
        "sigma20": liq.risk[-1], "volume": p.vol[-1, :p.n], "relative": liq.rv[-1],
        "eligible": np.isfinite(score[-1]), "rank": pd.Series(score[-1]).rank(ascending=False, method="first"),
    })
    return sorted(p.tickers[list(selected)].tolist()), features.loc[p.large]


def settle(p, history):
    """Mark the most recent *consecutive* block of recorded sessions. No backfills."""
    if not history or history[-1]["session"] != p.days[-1]:
        return None
    block = [history[-1]]
    for data in reversed(history[:-1]):
        if data["session"] != block[0]["signal"]:
            break
        block.insert(0, data)
    previous = []
    model = {}
    for data in block:
        if data["symbols"] != previous:
            model[p.days.get_loc(data["session"])] = {p.id[t]: 1/7 for t in data["symbols"]}
            previous = data["symbols"]
    lo = min(model)
    controls = {f"fixed_{m}": {lo: {j: 1/7 for j in p.baskets["20s", m]}} for m in (11, 12)}
    controls["USMV"] = {lo: {p.id["USMV"]: 1.}}
    results = {}
    for label, plan in {"model": model, **controls}.items():
        path = run(p, plan)
        krw, mdd = stats(path.krw[lo:])
        results[label] = dict(krw=krw, mdd=mdd, usd=stats(path.usd[lo:])[0],
                              last_krw=float(path.krw[-1]), last_usd=float(path.usd[-1]))
    return dict(first=p.days[lo], last=p.days[-1], count=len(block), results=results)


def record(root=RECORDS):
    now = datetime.now(timezone.utc)
    signal, session = signal_window(now)
    p = Panel()
    records = read_history(root)
    if records and records[-1]["session"] == session:
        return records[-1]
    for data in records:
        snap = root/data["session"]/"bars.csv"
        if snap.exists():
            extend(p, pd.read_csv(snap))
    rows = None
    if signal != p.days[-1]:
        rows = collect(p, signal, now)
        extend(p, rows)
    assert p.days[-1] == signal
    previous = records[-1] if records and records[-1]["session"] == signal else None
    selected, screen = select(p, previous["symbols"] if previous else ())
    measured = settle(p, records)
    captured = datetime.now(timezone.utc)
    if signal_window(captured) != (signal, session):
        raise ValueError("수집 중 개장해 기록을 중단했습니다.")
    dest = root/session
    dest.mkdir(parents=True, exist_ok=False)
    inputs = [HERE/"inputs_manifest.json", HERE/"CHALLENGE.md", dest/"features.csv"]
    if rows is not None:
        rows.to_csv(dest/"bars.csv", index=False, lineterminator="\n")
        inputs.append(dest/"bars.csv")
    if records:
        prior = root/records[-1]["session"]
        inputs.extend([prior/"observation.json", prior/"inputs_manifest.json"])
    screen.to_csv(dest/"features.csv", index=False, float_format="%.12g", lineterminator="\n")
    lock = dest/"inputs_manifest.json"
    m = manifest.write(lock, inputs, provider="Research observation only. Prior completed SIP session, dated holdings.")
    lock.write_bytes(lock.read_bytes().replace(b"\r\n", b"\n"))
    data = dict(model=MODEL, signal=signal, session=session, created_utc=captured.isoformat(timespec="seconds"),
                input=manifest.sha12(m), research_only=True, symbols=selected,
                continued=bool(previous), eligible=int(screen.eligible.sum()), through_signal=measured)
    validate_record(data)
    check_selection(data, dest, previous, p)
    (dest/"observation.json").write_text(json.dumps(data, indent=1, ensure_ascii=False)+"\n",
                                          encoding="utf-8", newline="\n")
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", action="store_true", help="개장 전 연구 후보를 잠그고 지난 회차를 채점")
    args = ap.parse_args()
    if args.record:
        data = record()
    else:
        records = read_history()
        if not records:
            print("사전 기록 없음")
            return
        data = records[-1]
    print("연구 관찰 전용", data["session"], "전일 종가", data["signal"], "입력", data["input"])
    print("후보 수", data["eligible"], "관찰 바구니(알파벳순)", ", ".join(data["symbols"]))
    screen = pd.read_csv(RECORDS/data["session"]/"features.csv", index_col="symbol")
    print("전날 거래량을 직전 63일 평균과 비교한 순위")
    for symbol, row in screen.loc[data["symbols"]].sort_values("rank").iterrows():
        print(f"  {int(row['rank']):2d}위  {symbol:6s}  {row['relative']:.2f}배")
    result = data["through_signal"]
    if result:
        print("끊기지 않은 사전 기록", result["first"], result["last"], result["count"], "거래일")
        for name, row in result["results"].items():
            label = {"model": "대형주 일일 순위", "fixed_11": "11월 고정", "fixed_12": "12월 고정"}.get(name, name)
            print(f"{label}  원화 {row['krw']:+.2%}  달러 {row['usd']:+.2%}  최대낙폭 {row['mdd']:.2%}")
    else:
        print("연속 사전 관찰 수익 미확정")


if __name__ == "__main__":
    try:
        main()
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
