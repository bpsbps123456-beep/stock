"""반박 검증(독립 재현·미래정보), 7월 이후 연구 후보 J1·U4 (2026-12-07).
engine 을 import 하지 않는다. 원자료(cache/sip_5Min, boats_5Min)와 results/costs.json 만으로 거래를 새로 만들고
../scratchpad 의 기준 거래(H.seq)와 거래 단위로 맞춘다. 미래정보 점검: 사건마다 신호 시각에서 원자료를 잘라 다시 계산.
결과: ../h2/verify3_repro.json, ../h2/verify3_repro_trades.csv
사용: py verify3_repro.py <ref_j1.csv> <ref_u4.csv>
"""
import json
import sys
from pathlib import Path

import exchange_calendars as xcals
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
ET = "America/New_York"
MIN = 60_000_000_000
HOUR = 60 * MIN
DAY = 24 * HOUR
CUT = pd.Timestamp("2026-12-04 20:00", tz=ET).value
EV0 = "2025-09-02"

_cal = xcals.get_calendar("XNYS", start="2025-01-01", end="2027-03-31").schedule.loc["2025-01-01":"2027-03-30"]
DAYS = _cal.index.values.astype("datetime64[D]")
OPENS = pd.DatetimeIndex(_cal["open"]).as_unit("ns").asi8
CLOSES = pd.DatetimeIndex(_cal["close"]).as_unit("ns").asi8
ENDS = np.array([pd.Timestamp(f"{d} 20:00", tz=ET).value for d in DAYS.astype(str)], np.int64)
COST = json.loads((ROOT / "results" / "costs.json").read_text(encoding="utf-8"))

RAW = pd.concat([pd.read_parquet(ROOT / "cache" / "sip_5Min.parquet"),
                 pd.read_parquet(ROOT / "cache" / "boats_5Min.parquet")], ignore_index=True)


def sidx(day):
    return int(np.searchsorted(DAYS, np.datetime64(day, "D")))


def five(sym, trunc=None):
    d = RAW[RAW.symbol == sym]
    t = pd.DatetimeIndex(d["start"]).as_unit("ns").asi8
    keep = t < CUT
    if trunc is not None:
        keep &= t < trunc
    d = d[keep].assign(t=t[keep]).sort_values("t", kind="stable")
    dup = int(d.t.duplicated().sum())
    t = d.t.to_numpy()
    loc = pd.DatetimeIndex(t, tz="UTC").tz_convert(ET)
    wall = (loc.hour.to_numpy() * 60 + loc.minute.to_numpy()).astype(np.int64)
    key = (loc + pd.Timedelta(hours=4)).normalize().tz_localize(None).values.astype("datetime64[D]")
    sd = np.searchsorted(DAYS, key).astype(np.int64)
    own = DAYS[np.clip(sd, 0, len(DAYS) - 1)] == key
    d, t, wall, sd = d[own], t[own], wall[own], sd[own]
    o, h, l, c = (d[k].to_numpy(float).copy() for k in ("open", "high", "low", "close"))
    f = np.flatnonzero(wall == 240)
    f = f[f > 0]
    o[f] = c[f - 1]
    h[f] = np.maximum(o[f], c[f])
    l[f] = np.minimum(o[f], c[f])
    ph = np.full(len(t), "overnight", object)
    reg = (t >= OPENS[sd]) & (t < CLOSES[sd])
    ph[(wall >= 240) & (wall < 1200) & (t < OPENS[sd])] = "pre"
    ph[reg] = "regular"
    ph[(t >= CLOSES[sd]) & (wall >= 240) & (wall < 1200)] = "after"
    mon = DAYS[sd].astype("datetime64[M]").astype(str)
    return dict(t=t, o=o, h=h, l=l, c=c, v=d.volume.to_numpy(float), wall=wall, sd=sd, ph=ph, mon=mon, dup=dup)


def half_spread(sym, b):
    base, mon = COST["half_spread"][sym], COST.get("monthly", {}).get(sym, {})
    return np.array([mon.get(p, {}).get(m, base[p]) for p, m in zip(b["ph"], b["mon"])])


def bars(b, size):
    m = (b["wall"] - 1200) % 1440
    no = m // size
    key = b["sd"] * 100000 + no
    st = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    last = np.r_[st[1:] - 1, len(key) - 1]
    start = b["t"][st] - (m[st] - no[st] * size) * MIN
    out = dict(o=b["o"][st], h=np.maximum.reduceat(b["h"], st), l=np.minimum.reduceat(b["l"], st), c=b["c"][last],
               start=start, end=np.minimum(start + size * MIN, ENDS[b["sd"][st]]), sd=b["sd"][st])
    out["row0"], out["row1"] = st, last
    return out


def ema(x, n):
    a = 2.0 / (n + 1)
    e = np.empty(len(x))
    e[0] = x[0]
    for i in range(1, len(x)):
        e[i] = a * x[i] + (1 - a) * e[i - 1]
    return e


def runs(red):
    r = np.zeros(len(red), int)
    for i in range(len(red)):
        r[i] = (r[i - 1] + 1 if i else 1) if red[i] else 0
    return r


def kst(t):
    hr = (np.asarray(t) % DAY) // HOUR
    return (hr >= 23) | (hr < 15)


def j1_events(sb, trunc=None):
    """SOXX 30분 24h, 빨간 봉 1개 뒤 형성 중 봉의 5분봉 종가 < 직전 봉 저가(처음) → k=2, 필터 EMA60 기울기 반전 j6."""
    B = bars(sb, 30)
    red = B["c"] < B["o"]
    run = runs(red)
    e60 = ema(B["c"], 60)
    s3 = np.full(len(e60), np.nan)
    s3[3:] = e60[3:] - e60[:-3]
    out = []
    for i in range(1, len(run)):
        if run[i - 1] != 1:
            continue
        rows = np.arange(B["row0"][i], B["row1"][i] + 1)
        hit = rows[sb["c"][rows] < B["l"][i - 1]]
        if not len(hit):
            continue
        r = hit[0]
        f = i - 1
        flt = bool(f >= 9 and s3[f] < 0 and np.nanmax(s3[f - 6:f]) > 0) if f >= 3 else False
        out.append(dict(i_bar=i, i_feat=f, t_sig=int(sb["t"][r] + 5 * MIN), px_sig=float(sb["c"][r]), sd=int(B["sd"][i]),
                        filt=flt, s3=float(s3[f]), prevmax=float(np.nanmax(s3[max(f - 6, 0):f])) if f >= 1 else np.nan))
    ev = pd.DataFrame(out)
    return ev[(ev.sd >= sidx(EV0))].reset_index(drop=True)


def u4_events(lb):
    """SOXL 40분 24h, 정확히 4번째 연속 빨간 봉이 닫힌 뒤(종가)."""
    B = bars(lb, 40)
    run = runs(B["c"] < B["o"])
    i = np.flatnonzero(run == 4)
    ev = pd.DataFrame(dict(i_bar=i, i_feat=i, t_sig=B["end"][i], px_sig=B["c"][i], sd=B["sd"][i], filt=True))
    return ev[(ev.sd >= sidx(EV0)) & (ev.t_sig < CUT)].reset_index(drop=True)


def trades(ev, xb, hs, tp, cap, kst_only=True):
    t = xb["t"]
    n = len(t)
    rows = []
    for e in ev.itertuples():
        j = int(np.searchsorted(t, e.t_sig, side="left"))
        if j >= n:
            continue
        if xb["wall"][j] == 240 and j + 1 < n:
            j += 1
        if t[j] - e.t_sig > 15 * MIN:
            continue
        if kst_only and not (kst(e.t_sig) and kst(t[j])):
            continue
        paid = xb["o"][j] * (1 + hs[j])
        sde = int(xb["sd"][j])
        base = sde + int(t[j] >= CLOSES[sde] - 5 * MIN)
        T = CLOSES[base + cap]
        jc = int(np.searchsorted(t, T, side="left")) - 1
        ok = jc >= j and T <= CUT and t[jc] >= T - 30 * MIN
        ret, tx, how = np.nan, -1, "nofill_exit"
        if ok:
            tgt = paid * (1 + tp) if tp > 0 else np.inf
            for q in range(j + 1, jc + 1):
                if xb["h"][q] >= tgt * (1 + max(0.0002, hs[q])):
                    ret, tx, how = max(xb["o"][q], tgt) / paid - 1, int(t[q] + 5 * MIN), "tp"
                    break
            if how != "tp":
                atT = jc + 1 < n and t[jc + 1] == T
                px = xb["o"][jc + 1] if atT else xb["c"][jc]
                ret, tx, how = px * (1 - hs[jc]) / paid - 1, int(T), "cap"
        rows.append(dict(t_sig=int(e.t_sig), px_sig=e.px_sig, t_entry=int(t[j]), epx=paid, sd_entry=sde, ph_entry=xb["ph"][j],
                         ret=ret, t_exit=tx, how=how, j_exit_ph=(xb["ph"][q] if how == "tp" else "regular"),
                         exit_bar_vol=(float(xb["v"][q]) if how == "tp" else np.nan)))
    df = pd.DataFrame(rows)
    take, free = np.zeros(len(df), bool), -1
    for k in np.argsort(df.t_entry.to_numpy(), kind="stable"):
        if np.isnan(df.ret.iat[k]) or df.t_exit.iat[k] < 0:
            continue
        if df.t_entry.iat[k] >= free:
            take[k], free = True, df.t_exit.iat[k]
    df["take"] = take
    return df


def summarize(df):
    out = {}
    for w, (a, b) in {"s1": ("2026-07-01", "2026-09-30"), "s2": ("2026-10-01", "2026-12-04"), "h2": ("2026-07-01", "2026-12-04")}.items():
        m = df["take"] & (df.sd_entry >= sidx(a)) & (df.sd_entry <= sidx(b))
        r = df.ret[m].to_numpy()
        out[w] = dict(n=int(len(r)), compound=float(np.prod(1 + r) - 1) if len(r) else None)
    return out


def compare(mine, ref, label):
    ref = ref.copy()
    k = ["t_sig"]
    mm = mine.merge(ref, on=k, how="outer", suffixes=("", "_ref"), indicator=True)
    both = mm[mm._merge == "both"]
    d = dict(label=label, mine=int(len(mine)), ref=int(len(ref)), only_mine=int((mm._merge == "left_only").sum()),
             only_ref=int((mm._merge == "right_only").sum()),
             max_abs_epx=float(np.nanmax(np.abs(both.epx - both.epx_ref))) if len(both) else None,
             max_abs_ret=float(np.nanmax(np.abs(both.ret - both.ret_ref))) if len(both) else None,
             nan_mismatch=int((both.ret.isna() != both.ret_ref.isna()).sum()),
             t_exit_mismatch=int(((both.t_exit != both.t_exit_ref) & both.ret.notna()).sum()),
             take_mismatch=int((both["take"] != both["take_ref"]).sum()))
    d["only_mine_t"] = [str(pd.Timestamp(x, tz="UTC").tz_convert(ET)) for x in mm.t_sig[mm._merge == "left_only"]]
    d["only_ref_t"] = [str(pd.Timestamp(x, tz="UTC").tz_convert(ET)) for x in mm.t_sig[mm._merge == "right_only"]]
    return d


def main(ref_j1, ref_u4):
    res = {}
    sx, sxs, sl = five("SOXX"), five("SOXS"), five("SOXL")
    res["dup_rows"] = {"SOXX": sx["dup"], "SOXS": sxs["dup"], "SOXL": sl["dup"]}
    hs = half_spread("SOXS", sxs)
    ev = j1_events(sx)
    evf = ev[ev.filt].reset_index(drop=True)
    j1 = trades(evf, sxs, hs, 0.08, 2)
    res["J1"] = summarize(j1)
    rj = pd.read_csv(ref_j1)
    res["J1_compare"] = compare(j1, rj[["t_sig", "epx", "ret", "t_exit", "take"]], "J1")
    # 필터 없는 사건 수도 비교(필터 전 단계 일치)
    res["J1_events_all_k2"] = int(len(ev))
    # 미래정보: 필터 통과 사건 각각에서 신호 시각에 잘라 다시
    la = []
    for e in evf.itertuples():
        sxt = five("SOXX", trunc=e.t_sig)
        evt = j1_events(sxt)
        hit = evt[evt.t_sig == e.t_sig]
        la.append(dict(t_sig=str(pd.Timestamp(e.t_sig, tz="UTC").tz_convert(ET)), found=bool(len(hit)),
                       same_px=bool(len(hit) and np.isclose(hit.px_sig.iat[0], e.px_sig)),
                       same_filt=bool(len(hit) and bool(hit.filt.iat[0]) == bool(e.filt)),
                       s3_diff=float(abs(hit.s3.iat[0] - e.s3)) if len(hit) else None))
    LA = pd.DataFrame(la)
    res["lookahead"] = dict(events=int(len(LA)), found=int(LA.found.sum()), same_px=int(LA.same_px.sum()),
                            same_filt=int(LA.same_filt.sum()), max_s3_diff=float(LA.s3_diff.max()))
    # 거래 세부(7월 이후)
    h2m = j1["take"] & (j1.sd_entry >= sidx("2026-07-01"))
    T = j1[h2m].copy()
    res["J1_h2_entry_phase"] = T.ph_entry.value_counts().to_dict()
    res["J1_h2_tp_exit_phase"] = T[T.how == "tp"].j_exit_ph.value_counts().to_dict()
    res["J1_h2_how"] = T.how.value_counts().to_dict()
    # U4
    ue = u4_events(sl)
    u4 = trades(ue, sxs, hs, 0.0, 0)
    res["U4"] = summarize(u4)
    ru = pd.read_csv(ref_u4)
    res["U4_compare"] = compare(u4, ru[["t_sig", "epx", "ret", "t_exit", "take"]], "U4")
    out = pd.concat([j1.assign(cand="J1"), u4.assign(cand="U4")])
    for c in ("t_sig", "t_entry", "t_exit"):
        out[c + "_et"] = pd.to_datetime(out[c].where(out[c] > 0), utc=True).dt.tz_convert(ET)
    out.to_csv(ROOT / "h2" / "verify3_repro_trades.csv", index=False, encoding="utf-8-sig")
    json.dump(res, open(ROOT / "h2" / "verify3_repro.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1,
              default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(json.dumps(res, ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
