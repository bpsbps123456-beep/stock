"""5세대 나스닥 확대 — 주 엔진(BRIEF §2·3). S2|60m|W2|K3을 유니버스 6개에 그대로 돌린다.

자료를 60분봉 판(Panel)으로 맞춘 뒤 한 계산(run)에 넣는다. 판을 만드는 길은 셋이다.
  - from_yahoo: Yahoo 60분봉(본 자료) + 상장 폐지 9종목 Alpaca 30분봉 합침
  - from_alpaca5m: 3세대 Alpaca 5분봉 캐시(구현 같은지 확인 (가)용)
판 정의: 세션마다 09:30 기준 60분 칸 k(하루 7개, 조기 폐장 4개)의 종가 C(칸에 체결이 없으면 직전 종가, 세션을 넘어
이어짐; 그 종목 체결이 없는 세션은 전부 결측), 세션 존재 P, 진입가 O9(09:30 칸 첫 체결 시가), 첫 체결 시가 FO,
세션 마지막 종가 LC.
실행: py engine.py  → ../results/main/ (daily_<U>.parquet, picks_<U>.csv, members.json)
"""
import json
import os
import sys
from datetime import date

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
W = os.path.dirname(HERE)
F = os.path.dirname(W)
CACHE = os.path.join(F, "cache")
OUT = os.path.join(W, "results", "main")
HALF = {date(2025, 7, 3), date(2025, 11, 28), date(2025, 12, 24), date(2026, 11, 27)}
OPEN_MIN, BPD, WIN = 570, 7, 2
UNIVERSES = ["U51", "U115", "N100", "N500", "NLIQ", "NALL"]
KS = (1, 3, 5, 10)
FIRST_ENTRY = date(2025, 3, 10)
LAST_SCORED_ENTRY = date(2026, 12, 17)
PATCH = {date(2025, 7, 3), date(2025, 11, 28), date(2025, 12, 24), date(2026, 11, 5), date(2026, 11, 27)}
DELISTED = ["AZPN", "CHAC", "COEP", "GV", "IAC", "PHH", "RDUS", "RSLS", "SWIN"]


# ───────────────────────── 판 만들기 ─────────────────────────
class Panel:
    def __init__(self, days):
        self.days = list(days)
        self.didx = {d: i for i, d in enumerate(self.days)}
        self.nb = np.array([4 if d in HALF else 7 for d in self.days])
        self.off = np.concatenate([[0], np.cumsum(self.nb)])
        self.NB = int(self.off[-1])
        self.T, self._c, self._p, self._o9, self._fo = [], [], [], [], []

    def add(self, sym, day, k, opn, cls, o9=None):
        """day·k·opn·cls: 칸 단위 배열(체결이 있는 칸만). o9: 세션별 진입가 dict(없으면 k=0 칸 시가)."""
        if len(day) == 0:
            return
        di = np.array([self.didx.get(d, -1) for d in day], dtype=int)
        k = np.asarray(k, dtype=int)
        ok = (di >= 0) & (k >= 0) & (k < np.where(di >= 0, self.nb[np.maximum(di, 0)], 0))
        di, k, opn, cls = di[ok], k[ok], np.asarray(opn)[ok], np.asarray(cls)[ok]
        if len(di) == 0:
            return
        g = self.off[di] + k
        c = np.full(self.NB, np.nan)
        c[g] = cls
        pres = np.zeros(len(self.days), bool)
        pres[np.unique(di)] = True
        c = pd.Series(c).ffill().to_numpy().copy()
        for i in np.where(~pres)[0]:
            c[self.off[i]:self.off[i + 1]] = np.nan
        fo = np.full(len(self.days), np.nan)
        order = np.lexsort((k, di))
        first = pd.DataFrame({"di": di[order], "o": opn[order]}).groupby("di")["o"].first()
        fo[first.index.to_numpy()] = first.to_numpy()
        o9v = np.full(len(self.days), np.nan)
        if o9 is None:
            z = k == 0
            o9v[di[z]] = opn[z]
        else:
            for d, v in o9.items():
                if d in self.didx:
                    o9v[self.didx[d]] = v
        self.T.append(sym)
        self._c.append(c)
        self._p.append(pres)
        self._o9.append(o9v)
        self._fo.append(fo)

    def finish(self):
        self.C = np.vstack(self._c)
        self.P = np.vstack(self._p)
        self.O9 = np.vstack(self._o9)
        self.FO = np.vstack(self._fo)
        last_bar = self.off[1:] - 1
        self.LC = self.C[:, last_bar]
        self.tix = {t: i for i, t in enumerate(self.T)}
        del self._c, self._p, self._o9, self._fo
        return self


def _et(df):
    idx = df.index
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    return idx.tz_convert("America/New_York")


def yahoo_days():
    spy = pd.read_parquet(os.path.join(CACHE, "yf60m_wide", "SPY.parquet"))
    idx = _et(spy)
    m = idx.hour * 60 + idx.minute
    reg = idx[(m >= OPEN_MIN) & (m < 960)]
    days = sorted(set(reg.date))
    cnt = pd.Series(1, index=reg.date).groupby(level=0).sum()
    short = sorted(d for d, n in cnt.items() if n < 7)
    expect = sorted(d for d in HALF if days[0] <= d <= days[-1])
    # 마지막 날(12/18)은 받는 시각에 장중이라 봉이 덜 찼다 — 시가만 쓴다. 11/05는 Yahoo 빈 봉(PATCH로 채움)
    assert sorted(set(short) - {days[-1]}) == sorted(set(expect) | {date(2026, 11, 5)}), (short, expect)
    return days


def _agg30(df, idx):
    """Alpaca 30분봉(정규장, 거래량 > 0) → 09:30 기준 60분 칸 (날짜, k, 시가, 종가).
    조기 폐장일은 13:00 전에 시작한 봉만 쓴다(13:00 봉은 종가 단일가 뒤 체결이 섞인다 — 독립 재구현이 찾음, 2026-12-19)."""
    m = idx.hour * 60 + idx.minute
    close = np.where(np.isin(idx.date, list(HALF)), 780, 960)
    ok = (m >= OPEN_MIN) & (m < close) & ((m - OPEN_MIN) % 30 == 0) & (df["Volume"].to_numpy() > 0)
    df, idx = df[ok], idx[ok]
    m = idx.hour * 60 + idx.minute
    g = pd.DataFrame({"d": idx.date, "k": (m - OPEN_MIN) // 60, "m": m, "o": df["Open"].to_numpy(),
                      "c": df["Close"].to_numpy()}).sort_values(["d", "m"])
    return g.groupby(["d", "k"], sort=True).agg(o=("o", "first"), c=("c", "last")).reset_index()


def _patch():
    p = os.path.join(CACHE, "alp30m_patch.parquet")
    d = pd.read_parquet(p)
    out = {}
    for s, g in d.groupby("symbol"):
        g = g.set_index("t")
        out[s] = _agg30(g, _et(g))
    return out


def from_yahoo(symbols):
    P = Panel(yahoo_days())
    patch = _patch()
    for s in symbols:
        p = os.path.join(CACHE, "yf60m_wide", f"{s}.parquet")
        if os.path.exists(p):
            df = pd.read_parquet(p)
            idx = _et(df)
            v = df["Volume"].to_numpy()
            # 거래량 0이어도 고가 > 저가면 체결이 있던 봉이다(Yahoo 거래량 결함: SWKS 12/07 09:30 등, 2026-12-19 확인).
            # 고가 = 저가인 거래량 0 봉만 체결 없음(상장 첫날 자리표시 봉 등).
            flat = (df["High"] <= df["Low"]).to_numpy()
            ok = np.isfinite(v) & ((v > 0) | ~flat) & df["Close"].notna().to_numpy() & df["Open"].notna().to_numpy()
            m = idx.hour * 60 + idx.minute
            ok &= ((m - OPEN_MIN) % 60 == 0) & (m >= OPEN_MIN) & (m < 960)
            ok &= ~np.isin(idx.date, list(PATCH))          # Yahoo 빈 봉이 있는 날은 Alpaca로 바꾼다
            idx, df = idx[ok], df[ok]
            m = idx.hour * 60 + idx.minute
            g = pd.DataFrame({"d": idx.date, "k": (m - OPEN_MIN) // 60, "o": df["Open"].to_numpy(),
                              "c": df["Close"].to_numpy()})
            if s in patch and len(g):
                # 바로 앞뒤 세션에 Yahoo 봉이 있는 날만 바꾼다(티커 재사용·상장 전 자료가 섞이지 않게: 예 2025년의 옛 P)
                have = set(g["d"])
                pos = {d: i for i, d in enumerate(P.days)}
                keep = [((pos[d] > 0 and P.days[pos[d] - 1] in have) or (pos[d] + 1 < len(P.days) and P.days[pos[d] + 1] in have))
                        if d in pos else False for d in patch[s]["d"]]
                g = pd.concat([g, patch[s].loc[keep, ["d", "k", "o", "c"]]]).sort_values(["d", "k"])
            P.add(s, g["d"].to_numpy(), g["k"].to_numpy(), g["o"].to_numpy(), g["c"].to_numpy())
        elif s in DELISTED:
            p = os.path.join(CACHE, "alp30m_delisted", f"{s}.parquet")
            if not os.path.exists(p):
                continue
            df = pd.read_parquet(p)
            g = _agg30(df, _et(df))
            P.add(s, g["d"].to_numpy(), g["k"].to_numpy(), g["o"].to_numpy(), g["c"].to_numpy())
    return P.finish()


def from_alpaca5m(folder, symbols, half):
    """3세대 5분봉 캐시 → 60분봉 판. 진입가 O9 = 09:30~10:00 첫 5분봉 시가(3세대 규칙)."""
    spy = pd.read_parquet(os.path.join(folder, "SPY.parquet"))
    m = spy.index.hour * 60 + spy.index.minute
    days = sorted(set(spy.index[(m >= OPEN_MIN) & (m < 960)].date))
    P = Panel(days)
    nslot = {d: (42 if d in half else 78) for d in days}
    for s in symbols:
        p = os.path.join(folder, f"{s}.parquet")
        if not os.path.exists(p):
            continue
        df = pd.read_parquet(p)
        m = df.index.hour * 60 + df.index.minute
        d = df.index.date
        lim = np.array([nslot.get(x, 0) for x in d])
        slot = (m - OPEN_MIN) // 5
        ok = (m >= OPEN_MIN) & ((m - OPEN_MIN) % 5 == 0) & (slot < lim)
        df = df[ok]
        m, d = m[ok], d[ok]
        g = pd.DataFrame({"d": d, "k": (m - OPEN_MIN) // 60, "o": df["Open"].to_numpy(), "c": df["Close"].to_numpy(),
                          "m": m}).sort_values(["d", "m"])
        b = g.groupby(["d", "k"]).agg(o=("o", "first"), c=("c", "last")).reset_index()
        f30 = g[g.m < 600].groupby("d")["o"].first().to_dict()
        P.add(s, b["d"].to_numpy(), b["k"].to_numpy(), b["o"].to_numpy(), b["c"].to_numpy(), o9=f30)
    return P.finish()


# ───────────────────────── 유니버스 ─────────────────────────
def symbols_table():
    return pd.read_csv(os.path.join(W, "inputs", "symbols.csv"))


def filter_inputs(panel):
    """Alpaca 분할 미반영 일봉(그날 실제 값) → (DV20, 종가) 판 종목 × 판 세션.
    DV20: 거래대금(거래량 × VWAP) t−19..t 중앙값. 상장(첫 거래량 > 0 행) 뒤 거래 없는 세션은 0, 상장 전은 뺀다.
    종가: 그날 Alpaca 일봉 종가(분할 미반영 = 그날 실제 가격). 없으면 NaN(→ 판 LC로 대신)."""
    d = pd.read_parquet(os.path.join(CACHE, "alp1d_wide_raw.parquet"))
    d["dv"] = (d["Volume"] * d["VWAP"].fillna(d["Close"])).where(d["Volume"] > 0, 0.0)
    sess = sorted(d.loc[d.symbol == "SPY", "date"])
    piv = d.pivot(index="date", columns="symbol", values="dv").reindex(sess)
    first = (piv > 0).idxmax()
    filled = piv.fillna(0.0)
    for s in piv.columns:  # 상장 전은 NaN으로 둔다
        filled.loc[filled.index < first[s], s] = np.nan
    med = filled.rolling(20, min_periods=1).median()
    want = [str(x) for x in panel.days]
    missing = [x for x in want if x not in med.index]
    assert not missing, missing[:5]
    med = med.reindex(index=want, columns=panel.T)
    px = d.pivot(index="date", columns="symbol", values="Close").reindex(index=want, columns=panel.T)
    return np.nan_to_num(med.to_numpy().T, nan=0.0), px.to_numpy().T


def member_fns(panel):
    st = symbols_table()
    nas = set(st.loc[st.src.isin(["nasdaq_active", "nasdaq_inactive"]), "symbol"])
    u51 = set(st.loc[st.semi51, "symbol"])
    u115 = set(st.loc[st.ai115, "symbol"])
    T = np.array(panel.T)
    isnas = np.array([t in nas for t in panel.T])
    fixed51 = np.array([i for i, t in enumerate(panel.T) if t in u51])
    fixed115 = np.array([i for i, t in enumerate(panel.T) if t in u115])
    DV, RAWPX = filter_inputs(panel)
    LC = np.where(np.isfinite(RAWPX), RAWPX, panel.LC)   # 가격 문턱은 그날 실제 가격(분할 미반영)

    def dyn(i, price, dv=None, top=None):
        elig = isnas & panel.P[:, i - 4:i + 1].all(axis=1) & np.nan_to_num(LC[:, i] >= price, nan=False)
        idx = np.where(elig)[0]
        if dv is not None:
            idx = idx[DV[idx, i] >= dv]
        if top is not None:
            o = np.lexsort((T[idx], -DV[idx, i]))
            idx = idx[o][:top]
        return np.sort(idx)

    return {
        "U51": lambda i: fixed51,
        "U115": lambda i: fixed115,
        "N100": lambda i: dyn(i, 5.0, top=100),
        "N500": lambda i: dyn(i, 5.0, top=500),
        "NLIQ": lambda i: dyn(i, 5.0, dv=10e6),
        "NALL": lambda i: dyn(i, 1.0, dv=1e6),
    }, DV


# ───────────────────────── 계산 ─────────────────────────
def slope(X):
    """X: 행 × n(60분봉 x). 누적합 L_k를 k=1..n에 회귀한 기울기 × 7. 결측이 있으면 NaN."""
    n = X.shape[1]
    L = np.cumsum(X, axis=1)
    k = np.arange(1, n + 1, dtype=float)
    kc = k - k.mean()
    return (L - L.mean(axis=1, keepdims=True)) @ kc / (kc @ kc) * BPD


def bar_returns(panel):
    C = panel.C
    R = np.full_like(C, np.nan)
    R[:, 1:] = C[:, 1:] / C[:, :-1] - 1
    return R, np.log1p(R)


def score(panel, R, LR, M, i):
    """결정 세션 i, 유니버스 행 M → (S2, S0W2). B는 M 안에서 봉마다 r이 있는 종목 평균. 엄격 결측은 NaN."""
    off = panel.off
    old = np.arange(off[i - 3], off[i - 1])
    rec = np.arange(off[i - 1], off[i + 1])
    cols = np.concatenate([old, rec])
    Rw = R[np.ix_(M, cols)]
    with np.errstate(invalid="ignore"):
        B = np.nanmean(Rw, axis=0)
    X = LR[np.ix_(M, cols)] - np.log1p(B)[None, :]
    valid = np.isfinite(X).all(axis=1) & panel.P[M, i - 3:i + 1].all(axis=1)
    no = len(old)
    s2 = slope(X[:, no:]) - slope(X[:, :no])
    s0 = X[:, no:].sum(axis=1)
    return np.where(valid, s2, np.nan), s0


def run(panel, members, kmax=10, first_decision=None, last_entry=None):
    """members(i) → 판 행 번호 배열. 반환: 결정일별 순위 목록(상위 kmax)과 EW·가격."""
    R, LR = bar_returns(panel)
    days, T = panel.days, panel.T
    nd = len(days)
    rows, picks = [], []
    for i in range(4, nd - 1):
        e = i + 1
        if first_decision and days[i] < first_decision:
            continue
        if last_entry and days[e] > last_entry:
            break
        M = members(i)
        if len(M) == 0:
            continue
        s2, s0 = score(panel, R, LR, M, i)
        # 가격: 진입 O9[e], 청산 O9[e+1] → FO[e+1] → LC[e]
        ent = panel.O9[M, e]
        has_next = e + 1 < nd
        if has_next:
            x1, x2 = panel.O9[M, e + 1], panel.FO[M, e + 1]
            ex = np.where(np.isfinite(x1), x1, np.where(np.isfinite(x2), x2, panel.LC[M, e]))
            fb = ~np.isfinite(x1)
        else:
            ex = np.full(len(M), np.nan)
            fb = np.zeros(len(M), bool)
        r_all = ex / ent - 1
        okp = np.isfinite(r_all)
        ew = float(np.mean(r_all[okp])) if okp.any() else np.nan
        cand = np.where(np.isfinite(s2))[0]
        if len(cand) == 0:
            continue
        tk = np.array([T[a] for a in M[cand]])
        order = cand[np.lexsort((tk, -s0[cand], -s2[cand]))][:kmax]
        rows.append(dict(decision=days[i], entry=days[e], ew=ew, n_members=len(M), n_valid=len(cand),
                         n_ew=int(okp.sum()), scored=has_next))
        for rk, a in enumerate(order, 1):
            picks.append(dict(decision_date=str(days[i]), entry_date=str(days[e]), rank=rk, ticker=T[M[a]],
                              S2=s2[a], S0W2=s0[a], entry_px=ent[a], exit_px=ex[a], ret=r_all[a],
                              held=bool(np.isfinite(ent[a])), exit_fallback=bool(fb[a] and np.isfinite(ent[a]))))
    return pd.DataFrame(rows), pd.DataFrame(picks)


def daily_k(rows, picks, k):
    """상위 k 일수익: 산 종목(진입가 있음) 평균, 없으면 0."""
    p = picks[picks["rank"] <= k]
    held = p[p.held]
    r = held.groupby("entry_date")["ret"].mean()
    nh = held.groupby("entry_date").size()
    fbk = held.groupby("entry_date")["exit_fallback"].sum()
    out = rows.copy()
    out["entry_date"] = out["entry"].astype(str)
    out = out.set_index("entry_date")
    out["ret"] = r.reindex(out.index).fillna(0.0)
    out["n_held"] = nh.reindex(out.index).fillna(0).astype(int)
    out["n_fallback"] = fbk.reindex(out.index).fillna(0).astype(int)
    return out


def bench(panel, sym):
    i = panel.tix[sym]
    o = panel.O9[i]
    return pd.Series(o[1:] / o[:-1] - 1, index=[str(d) for d in panel.days[:-1]])  # 진입일 → 다음 시가


def open_fix(panel, tol=0.02):
    """민감도(본값 아님): Yahoo 09:30 시가가 Alpaca 공식 시가(그날 종가 배율로 조정 기준을 맞춤)와 2% 넘게 다르면
    Alpaca 쪽으로 바꾼다. Yahoo가 갭 날 시가를 전일 종가로 찍은 경우(2025-12-09 등)를 걸러 낸다(QA 3번).
    반환: 바꾼 O9, 바꾼 칸 수."""
    d = pd.read_parquet(os.path.join(CACHE, "alp1d_wide.parquet"))
    want = [str(x) for x in panel.days]
    ao = d.pivot(index="date", columns="symbol", values="Open").reindex(index=want, columns=panel.T).to_numpy().T
    ac = d.pivot(index="date", columns="symbol", values="Close").reindex(index=want, columns=panel.T).to_numpy().T
    with np.errstate(invalid="ignore", divide="ignore"):
        norm = ao * (panel.LC / ac)
        bad = np.isfinite(panel.O9) & np.isfinite(norm) & (np.abs(panel.O9 / norm - 1) > tol)
    return np.where(bad, norm, panel.O9), int(bad.sum())


def main():
    os.makedirs(OUT, exist_ok=True)
    st = symbols_table()
    panel = from_yahoo(st["symbol"].tolist())
    print("판", len(panel.T), "종목", len(panel.days), "세션", panel.days[0], panel.days[-1], flush=True)
    fns, DV = member_fns(panel)
    meta = {"tickers_in_panel": len(panel.T), "sessions": len(panel.days), "first": str(panel.days[0]),
            "last": str(panel.days[-1]), "universes": {}}
    for U in UNIVERSES:
        rows, picks = run(panel, fns[U], kmax=max(KS), first_decision=None, last_entry=None)
        picks.to_csv(os.path.join(OUT, f"picks_{U}.csv"), index=False)
        rows.to_csv(os.path.join(OUT, f"rows_{U}.csv"), index=False)
        for k in KS:
            d = daily_k(rows, picks, k)
            d = d[(d.index >= str(FIRST_ENTRY)) & (d.index <= str(LAST_SCORED_ENTRY)) & d.scored]
            d[["ret", "ew", "n_members", "n_valid", "n_ew", "n_held", "n_fallback"]].to_parquet(
                os.path.join(OUT, f"daily_{U}_K{k}.parquet"))
        nm = rows.set_index(rows.entry.astype(str))["n_members"]
        nm = nm[(nm.index >= str(FIRST_ENTRY))]
        meta["universes"][U] = {"members_min": int(nm.min()), "members_median": float(nm.median()),
                                "members_max": int(nm.max())}
        print(U, meta["universes"][U], flush=True)
    # 민감도: 시가 보정(K3만)
    o9_fixed, nfix = open_fix(panel)
    panel.O9 = o9_fixed
    meta["open_fix_cells"] = nfix
    for U in UNIVERSES:
        rows, picks = run(panel, fns[U], kmax=3)
        d = daily_k(rows, picks, 3)
        d = d[(d.index >= str(FIRST_ENTRY)) & (d.index <= str(LAST_SCORED_ENTRY)) & d.scored]
        d[["ret", "ew", "n_members", "n_valid", "n_ew", "n_held", "n_fallback"]].to_parquet(
            os.path.join(OUT, f"daily_{U}_K3_openfix.parquet"))
        picks.to_csv(os.path.join(OUT, f"picks_{U}_openfix.csv"), index=False)
    print("시가 보정 칸", nfix, flush=True)
    b = pd.DataFrame({s: bench(panel, s) for s in ("SPY", "QQQ", "SOXX")})
    b.to_parquet(os.path.join(OUT, "bench.parquet"))
    # 진단용 사전 값: DV20·종가(결정일)
    np.save(os.path.join(F, "cache", "wide_dv20.npy"), DV)
    pd.Series(panel.T).to_csv(os.path.join(F, "cache", "wide_panel_tickers.csv"), index=False)
    json.dump(meta, open(os.path.join(OUT, "members.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
