"""엔진 체결 감사(2026-12-07, 청산·비용·체결 감사). engine.exit_matrix 거래 12개를 원 5분봉에서 독립 재계산해 대조한다.
독립 구현: 시간대(야간·프리·정규·애프터)는 exchange_calendars 일정과 ET 벽시계로, 한국 잠든 시간은 Asia/Seoul 시계로,
세션일·종가 시각·청산 규칙(C·H·K·신호·손절·목표·추적)은 이 파일에서 다시 짠다. 공유하는 것은 원 5분봉(E.base5),
신호 시간봉(E.bars), 반 호가 표(E.load_costs)뿐이다. 사건 자체(음봉 k개 연속·break 조건)도 다시 확인한다.
결과: ../results/audit_fills.csv
사용: py audit_fills.py
"""
import numpy as np
import pandas as pd
import exchange_calendars as xcals

import engine as E

ET, KST = "America/New_York", "Asia/Seoul"
CAL = xcals.get_calendar("XNYS", start="2025-01-01", end="2027-03-31")
SCH = CAL.schedule.loc["2025-01-01":"2027-03-30"]
SESS = pd.DatetimeIndex(SCH.index).tz_localize(None) if SCH.index.tz is not None else pd.DatetimeIndex(SCH.index)
OPEN = pd.DatetimeIndex(SCH["open"]).tz_convert("UTC")
CLOSE = pd.DatetimeIndex(SCH["close"]).tz_convert("UTC")
COST = E.load_costs()
NS5 = pd.Timedelta(minutes=5)

# (pair, size, mode, red, entry, exec, k, exit, 고르는 조건)
PLAN = [
    ("SOXL>SOXS", 40, "24h", "co", "close", "free", 3, "C0", "any"),
    ("SOXL>SOXS", 40, "24h", "co", "break", "free", 4, "C1", "any"),
    ("SOXL>SOXS", 40, "24h", "co", "break", "kst", 3, "K_NEXT", "any"),
    ("QQQ>SQQQ", 60, "reg", "co", "close", "free", 3, "SL3TP3|C0", "early"),
    ("QQQ>SQQQ", 30, "ext", "cc", "break", "free", 4, "SL0TP5|C1", "early"),
    ("IBIT>SBIT", 40, "24h", "co", "close", "kst", 3, "G|C1", "deferred"),
    ("BTC>SBIT", 60, "24h", "co", "close", "free", 3, "H3", "any"),
    ("BTC>SBIT", 40, "24h", "co", "break", "kst", 4, "K_END", "any"),
    ("SOXX>SOXS", 20, "24h", "co", "close", "kst", 3, "TR3|C1", "early"),
    ("SOXL>SOXS", 60, "ext", "co", "close", "free", 2, "E20|C2", "early"),
    ("QQQ>SQQQ", 40, "24h", "co", "close", "kst", 3, "H6", "deferred"),
    ("IBIT>SBIT", 80, "24h", "cc", "break", "free", 5, "G+SL3|C2", "early"),
]


def phase(ts):
    """5분봉 시작 시각(UTC Timestamp) → 시간대 이름."""
    loc = ts.tz_convert(ET)
    wall = loc.hour * 60 + loc.minute
    sday = (loc + pd.Timedelta(hours=4)).tz_localize(None).normalize()
    i = SESS.searchsorted(sday)
    if i < len(SESS) and SESS[i] == sday and OPEN[i] <= ts < CLOSE[i]:
        return "regular"
    if 240 <= wall < 1200:
        return "pre" if (i < len(SESS) and SESS[i] == sday and ts < OPEN[i]) else "after"
    return "overnight"


def session_of(ts):
    loc = ts.tz_convert(ET)
    sday = (loc + pd.Timedelta(hours=4)).tz_localize(None).normalize()
    return SESS.searchsorted(sday)


def sleeping(ts):
    h = ts.tz_convert(KST).hour
    return 0 <= h < 8


def defer(ts):
    """한국 00:00~08:00 이면 그날 한국 08:00 으로."""
    k = ts.tz_convert(KST)
    if k.hour < 8:
        return k.normalize().replace(hour=8).tz_convert("UTC")
    return ts


def recompute(pair, size, mode, red, entry, execmode, k, exit_name, row):
    src, exe = E.PAIRS[pair]
    b = E.bars(src, size, mode)
    x = E.base5(exe)
    t = pd.DatetimeIndex(x["t"], tz="UTC")
    o, h, lo, c = x["o"], x["h"], x["l"], x["c"]
    cost = COST[exe]
    note = []
    # 1) 사건 확인
    ib = int(row["i_bar"])
    opn, cls = b["open"].to_numpy(), b["close"].to_numpy()
    isred = cls < opn
    if red == "cc":
        isred &= cls < np.r_[np.inf, cls[:-1]]
    if entry == "close":
        run_ok = isred[ib - k + 1: ib + 1].all() and not isred[ib - k]
        tsig = pd.Timestamp(int(b["end"].iat[ib]), tz="UTC")
    else:
        run_ok = isred[ib - k + 1: ib].all() and not isred[ib - k]
        rows = np.flatnonzero(b.attrs["sub_bar"] == ib)
        sub = b.attrs["sub_rows"][rows]
        bs = E.base5(src)
        hit = np.flatnonzero(bs["c"][sub] < b["low"].iat[ib - 1])
        tsig = pd.Timestamp(int(bs["t"][sub[hit[0]]]), tz="UTC") + NS5 if len(hit) else None
        run_ok &= len(hit) > 0
    if not run_ok:
        note.append("사건 재확인 실패")
    # 2) 진입
    ej = int(t.searchsorted(tsig, side="left"))
    if t[ej] - tsig > pd.Timedelta(minutes=15):
        return dict(note="미체결")
    if execmode == "kst" and (sleeping(tsig) or sleeping(t[ej])):
        note.append("kst 진입 불가인데 엔진 체결")
    epx = o[ej] * (1 + cost[phase(t[ej])])
    t_in = t[ej]

    def market(T):
        if execmode == "kst":
            T = defer(T)
        j = int(t.searchsorted(T, side="left"))
        if execmode == "kst" and j < len(t) and sleeping(t[j]):
            j = int(t.searchsorted(defer(t[j]), side="left"))
        return j, o[j] * (1 - cost[phase(t[j])]), t[j]

    def at_close_T(T, use_reg=True):
        j = int(t.searchsorted(T, side="left")) - 1
        if j < ej or t[j] < T - pd.Timedelta(minutes=30):
            return None
        hs = cost["regular"] if use_reg else cost[phase(t[j])]
        return j, c[j] * (1 - hs), T

    def close_n(n):
        s = session_of(t_in)
        if t_in >= CLOSE[s] - NS5:
            s += 1
        return at_close_T(CLOSE[s + n])

    s0 = ib + (0 if entry == "break" else 1)
    bend = b["end"].to_numpy()
    name = exit_name
    sl = tp = tr = 0.0
    base_rule = name
    if name.startswith("SL"):
        a, cap = name.split("|")
        sl, tp = int(a[2:a.index("TP")]) / 100, int(a[a.index("TP") + 2:]) / 100
        base_rule = cap
    elif name.startswith("TR"):
        a, cap = name.split("|")
        tr = int(a[2:]) / 100
        base_rule = cap
    elif name.startswith("G+SL"):
        sl = int(name[4:name.index("|")]) / 100
        base_rule = "G|" + name.split("|")[1]

    if base_rule[0] == "C":
        fin = close_n(int(base_rule[1:]))
    elif base_rule[0] == "H":
        T = pd.Timestamp(int(bend[s0 + int(base_rule[1:]) - 1]), tz="UTC")
        fin = market(max(T, t_in + pd.Timedelta(1)))
    elif base_rule == "K_END":
        T = t_in.normalize() + pd.Timedelta(hours=15)
        if T < t_in + pd.Timedelta(hours=1):
            T += pd.Timedelta(days=1)
        fin = None
        for _ in range(5):
            fin = at_close_T(T, use_reg=False)
            if fin is not None:
                break
            T += pd.Timedelta(days=1)
    elif base_rule == "K_NEXT":
        T = t_in.normalize() + pd.Timedelta(hours=23)
        if T < t_in + pd.Timedelta(hours=4):
            T += pd.Timedelta(days=1)
        fin = market(T)
    else:
        kind, cap = base_rule.split("|")
        cc = b["close"].to_numpy()
        if kind == "G":
            cond = cc > b["open"].to_numpy()
        elif kind == "GH":
            cond = cc > np.r_[np.inf, b["high"].to_numpy()[:-1]]
        elif kind in ("E10", "E20"):
            cond = cc > E.ema(cc, int(kind[1:]))
        elif kind == "RS30":
            cond = E.rsi(cc, 14) <= 30
        mm = s0 + int(np.argmax(cond[s0:])) if cond[s0:].any() else None
        capf = close_n(int(cap[1:]))
        fin = capf
        if mm is not None:
            Tsig = pd.Timestamp(int(bend[mm]), tz="UTC")
            mk = market(max(Tsig, t_in + pd.Timedelta(1)))
            if capf is None or mk[2] < capf[2]:
                fin = mk
                note.append(f"신호 청산(신호 봉 끝 {Tsig.tz_convert(KST):%m-%d %H:%M} KST)")
    if fin is None:
        return dict(note="기한 없음")
    j_fin, px_fin, t_fin = fin
    # 손절·목표·추적: 진입 다음 봉부터 기한 앞 봉까지
    se = j_fin if base_rule[0] == "C" or base_rule == "K_END" else j_fin - 1
    peak = epx
    ret, t_out, how = px_fin / epx - 1, t_fin, "기한"
    for j in range(ej + 1, se + 1):
        lvl = epx * (1 - sl) if sl > 0 else -1
        if tr > 0:
            lvl = max(lvl, peak * (1 - tr))
        if lvl > 0 and lo[j] <= lvl:
            ret, t_out, how = min(o[j], lvl) * (1 - cost[phase(t[j])]) / epx - 1, t[j] + NS5, "손절"
            break
        if tp > 0 and h[j] >= epx * (1 + tp) * 1.0002:
            ret, t_out, how = max(o[j], epx * (1 + tp)) / epx - 1, t[j] + NS5, "목표"
            break
        peak = max(peak, h[j])
    if how != "기한":
        note.append(f"{how} {phase(t_out - NS5)}")
    if execmode == "kst" and how == "기한" and base_rule[0] in "HKG" and t_fin != fin[2]:
        pass
    return dict(sig=tsig, t_entry=t_in, epx=epx, entry_phase=phase(t_in), t_exit=t_out, ret=ret, how=how,
                note="; ".join(note))


def main():
    rng = np.random.default_rng(20261207)
    out = []
    for pair, size, mode, red, entry, execmode, k, xname, pick in PLAN:
        ev, R, XT = E.exit_matrix(pair, size, mode, red, entry, execmode)
        s = E.EXIT_NAMES.index(xname)
        m = (ev["k"].to_numpy() == k) & E.window_mask(ev["sd_entry"].to_numpy(), "y2026") & ~np.isnan(R[:, s])
        cand = np.flatnonzero(m)
        if pick == "early":     # 손절·목표·추적·신호로 기한보다 먼저 나간 거래
            dname = E.EXITS[s]["dl"]
            if "|" in dname and not xname.startswith("G+SL"):
                dname = dname.split("|")[1]     # 신호 청산: 상한 종가보다 먼저 나간 거래
            dl = E.deadlines(E.PAIRS[pair][0], size, mode, entry, ev.iloc[cand], E.exec_arrays(E.PAIRS[pair][1]),
                             execmode)[dname][4]
            cand = cand[XT[cand, s] != dl]
        elif pick == "deferred":  # 잠든 시간에 생긴 시장가 청산을 한국 08:00 으로 미룬 거래
            hr = (XT[cand, s] // E.NS_HOUR) % 24
            mins = (XT[cand, s] // E.NS_MIN) % 60
            cand = cand[(hr == 23) & (mins <= 5)]
        e = int(rng.choice(cand))
        row = ev.iloc[e]
        eng = dict(t_entry=pd.Timestamp(int(row["t_entry"]), tz="UTC"), epx=float(row["epx"]),
                   t_exit=pd.Timestamp(int(XT[e, s]), tz="UTC"), ret=float(R[e, s]))
        rc = recompute(pair, size, mode, red, entry, execmode, k, xname, row)
        ok = (rc.get("t_entry") == eng["t_entry"] and abs(rc.get("epx", np.nan) - eng["epx"]) < 1e-9
              and rc.get("t_exit") == eng["t_exit"] and abs(rc.get("ret", np.nan) - eng["ret"]) < 1e-9)
        out.append({"pair": pair, "size": size, "mode": mode, "red": red, "entry": entry, "exec": execmode, "k": k,
                    "exit": xname, "pick": pick, "event_row": e,
                    "t_sig_kst": pd.Timestamp(int(row["t_sig"]), tz="UTC").tz_convert(KST).strftime("%Y-%m-%d %H:%M"),
                    "eng_entry_kst": eng["t_entry"].tz_convert(KST).strftime("%Y-%m-%d %H:%M"),
                    "rc_entry_kst": rc["t_entry"].tz_convert(KST).strftime("%Y-%m-%d %H:%M") if "t_entry" in rc else "",
                    "entry_phase": rc.get("entry_phase", ""),
                    "eng_epx": eng["epx"], "rc_epx": rc.get("epx", np.nan),
                    "eng_exit_kst": eng["t_exit"].tz_convert(KST).strftime("%Y-%m-%d %H:%M"),
                    "rc_exit_kst": rc["t_exit"].tz_convert(KST).strftime("%Y-%m-%d %H:%M") if "t_exit" in rc else "",
                    "eng_ret": eng["ret"], "rc_ret": rc.get("ret", np.nan), "rc_how": rc.get("how", ""),
                    "note": rc.get("note", ""), "match": bool(ok)})
    df = pd.DataFrame(out)
    df.to_csv(E.RESULTS / "audit_fills.csv", index=False, float_format="%.8g")
    pd.set_option("display.width", 300)
    pd.set_option("display.max_columns", 30)
    print(df.drop(columns=["red", "event_row"]).to_string(index=False))
    print("일치", int(df["match"].sum()), "/", len(df))


if __name__ == "__main__":
    main()
