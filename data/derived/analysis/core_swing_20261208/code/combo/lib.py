"""Stream A5 combo: account = 7 slots of 1/7. Core = top N of the weekly 7-stock rule (1/7 each),
sleeve = (7-N) slots filled by cash / the rule's other names / 40-min EMA swing trades / trend-S names.

Accounting (dollars, start 1.0)
- Weekly books (core, S1 rest names, S4 trend names) follow core_topn.engine.simulate exactly: dollar
  holdings drift open-to-open (r_on), close marks = holding x (1 + r_id) (not persisted). Rebalance at the
  rule's open k: traded = sum|w_new*V - D_old|, cost 0.10% x traded, D_new = w_new * (V - cost).
  Core prices = desk book snapshot (core_topn); trend names = tab_compare daily bars (as trend_carry).
- Intraday sleeve (S2/S3/S5): trades come from ema40.engine per symbol (U_T, exe X1, fill_cost).
  Slots: candidates sorted by (entry fill time, this week's residual-momentum rank, ticker); a trade is
  taken only if a sleeve slot is free (exits at or before that minute free their slot first) and the
  symbol is not a core name in force (latest rebalance day <= entry date). Each taken trade invests
  exactly 1/7 of the account value at entry: V = cash + weekly books at last daily mark (today's open
  if the entry is at/after 09:30, else previous close) + open sleeve positions at the last 1-min close.
  shares = A / (entry_px (1 + ce)); exit cash = shares x exit_px (1 - cx). 'mtm' trades never exit.
  Sleeve positions are marked at each session's regular close with the last 1-min close (common.minute).
- Events at a session: [after-hours of previous day + pre-market] -> open drift + rebalance at 09:30 ->
  [regular-hours events] -> close mark. Events after the last session's close are ignored.
"""
from __future__ import annotations

import importlib.util
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
sys.path.insert(0, CODE)
import common as C  # noqa: E402


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


CE = _load("core_engine", os.path.join(CODE, "core_topn", "engine.py"))
# numba's on-disk cache pickles the module name 'engine', so the ema40 engine must be imported under that name
sys.path.insert(0, os.path.join(CODE, "ema40"))
import engine as XE  # noqa: E402
sys.path.insert(0, os.path.join(CODE, "trend_carry"))
import tc_lib as TL  # noqa: E402

from desk import marketdata  # noqa: E402
from desk import strategies as S  # noqa: E402

OUT = os.path.join(C.RESULTS, "combo")
CACHE = os.path.join(C.CACHE, "combo")
CORE_COST = 0.0010
NS_MIN = 60_000_000_000
NS_DAY = 86_400_000_000_000

CFG_S2_REG = XE.Cfg(sess="reg", L=60, F=10, S=25, cond="B", d=0.005, stop=None, maxhold=None, exe="X1")
CFG_S2_EXT = XE.Cfg(sess="ext", L=60, F=10, S=25, cond="B", d=0.005, stop=None, maxhold=None, exe="X1")
# A3 shortlist: best U_T config by SEL t with exe X1 (n_SEL 667, t 2.64; L irrelevant for cond N).
CFG_S3 = XE.Cfg(sess="ext", L=40, F=10, S=20, cond="N", d=0.015, stop=None, maxhold=10, exe="X1")


def ts_ns(day: str, hhmm: str) -> int:
    return int(pd.Timestamp(f"{day} {hhmm}", tz=C.ET).tz_convert("UTC").value)


# ───────────────────────── context (book, decisions, prices) ─────────────────────────
class Ctx:
    def __init__(self, cut: str | None = None):
        self.cut = cut
        CE.marketdata.history = CE._snapshot_history
        marketdata.history = CE._snapshot_history
        self.book = S.load_book(through=cut or CE.THROUGH)
        b = self.book
        self.k0 = CE.decision_days(b)
        self.days = b.days[self.k0:]
        if cut:
            self.days = [d for d in self.days if d <= cut]
        ranks = _LazyRanks(b)
        self.dec = CE.rule_walk(b, self.k0, ranks)
        self.panel = CE.Panel(b)
        # session open / close times (close = last regular QQQ minute + 1 min)
        q = C.minute("QQQ")
        qr = q[q["reg"].to_numpy()]
        last = qr.groupby(qr["date"]).apply(lambda x: x.index[-1])
        close_map = {str(d.date()): int(pd.Timestamp(t).tz_convert("UTC").value) + NS_MIN for d, t in last.items()}
        self.open_ns = np.array([ts_ns(d, "09:30") for d in self.days], np.int64)
        self.close_ns = np.array([close_map[d] for d in self.days], np.int64)
        # rebalance calendar (in force for entries)
        self.reb_days = sorted(d["day"] for d in self.dec.values())
        self.reb_by_day = {d["day"]: d for d in self.dec.values()}

    def core_tickers(self, n, order):
        """{rebalance day: (kept tickers, rest tickers, target {key: w})}."""
        out = {}
        b = self.book
        for k, d in self.dec.items():
            tgt, kept, rest = CE.k_target(b, d, n, order, "slot")
            out[d["day"]] = {"k": k, "kept": [b.ticker[x] for x in kept], "rest": [b.ticker[x] for x in rest],
                             "kept_keys": list(kept), "rest_keys": list(rest),
                             "target": tgt, "rank": {b.ticker[x]: r for x, r in d["rank"].items()}}
        return out

    def in_force(self, day: str) -> str | None:
        i = np.searchsorted(np.array(self.reb_days), day, side="right") - 1
        return self.reb_days[i] if i >= 0 else None


class _LazyRanks(dict):
    def __init__(self, book):
        super().__init__()
        self.book = book

    def __missing__(self, k):
        v = S.momentum_ranking(self.book, k, self.book.days[k])
        self[k] = v
        return v


# ───────────────────────── weekly price panel (core keys + trend tickers) ─────────────────────────
class WeeklyPanel:
    """r_on / r_id over ctx.days for every weekly-book key: book keys ('K:'+key) and trend tickers ('T:'+sym)."""

    def __init__(self, ctx: Ctx, trend_syms):
        b, k0, nd = ctx.book, ctx.k0, len(ctx.days)
        p = ctx.panel
        self.keys = ["K:" + k for k in p.keys]
        r_on = [p.r_on[k0:k0 + nd]]
        r_id = [p.r_id[k0:k0 + nd]]
        bars = TL.tab_bars(trend_syms)
        idx = pd.DatetimeIndex(ctx.days)
        tk = []
        for s in sorted(bars):
            bb = bars[s]
            if ctx.cut:
                bb = bb[bb.index <= pd.Timestamp(ctx.cut)]
            o = bb["Open"].reindex(idx).to_numpy(float)
            c = bb["Close"].reindex(idx).to_numpy(float)
            with np.errstate(divide="ignore", invalid="ignore"):
                ro = np.zeros(nd)
                ok = np.zeros(nd, bool)
                ok[1:] = np.isfinite(o[1:]) & np.isfinite(o[:-1]) & (o[:-1] > 0)
                ro[1:] = np.where(ok[1:], o[1:] / o[:-1] - 1, 0.0)
                ok2 = np.isfinite(o) & np.isfinite(c) & (o != 0) & (c != 0)
                ri = np.where(ok2, c / o - 1, 0.0)
            r_on.append(ro[:, None])
            r_id.append(ri[:, None])
            tk.append(s)
        self.trend_open = {s: bars[s]["Open"].reindex(idx).to_numpy(float) for s in tk}
        self.keys += ["T:" + s for s in tk]
        self.r_on = np.column_stack(r_on)
        self.r_id = np.column_stack(r_id)
        self.idx = {k: i for i, k in enumerate(self.keys)}


# ───────────────────────── candidate trades (ema40 engine) ─────────────────────────
def candidate_trades(ctx: Ctx, cfg, syms, cost_reg=C.COST_REG, cost_ext=C.COST_EXT) -> pd.DataFrame:
    member = XE.universe_member("U_T")
    frames = []
    for s in syms:
        if ctx.cut:
            md = C.minute(s)
            md = md[md["date"] <= pd.Timestamp(ctx.cut)]
            bd = C.bars(s, 40, cfg.sess)
            bd = bd[bd["date"] <= pd.Timestamp(ctx.cut)]
            if md.empty or len(bd) < 3:
                continue
            t = XE.trades(s, cfg, member, minute_df=md, bars_df=bd, cost_reg=cost_reg, cost_ext=cost_ext)
        else:
            t = XE.trades(s, cfg, member, cost_reg=cost_reg, cost_ext=cost_ext)
        if len(t):
            frames.append(t)
    df = pd.concat(frames, ignore_index=True)
    df["t_in"] = pd.DatetimeIndex(df["entry_fill"]).tz_convert("UTC").as_unit("ns").asi8
    df["t_out"] = np.where(df["reason"] == "mtm", np.iinfo(np.int64).max,
                           pd.DatetimeIndex(df["exit_fill"]).tz_convert("UTC").as_unit("ns").asi8)
    df["ce"] = np.where(df["entry_ext"], cost_ext, cost_reg)
    df["cx"] = np.where(df["exit_ext"], cost_ext, cost_reg)
    df["in_day"] = [str(x.date()) for x in pd.DatetimeIndex(df["entry_fill"]).tz_convert(C.ET)]
    return df


def select_trades(ctx: Ctx, cands: pd.DataFrame, core: dict, slots: int) -> tuple[pd.DataFrame, dict]:
    """Slot allocation. core: {rebalance day: {'kept': [...], 'rank': {ticker: rank}}}."""
    if slots <= 0 or cands is None or len(cands) == 0:
        return cands.iloc[0:0] if cands is not None else None, {"skipped_core": 0, "skipped_full": 0}
    rf = [ctx.in_force(d) for d in cands["in_day"]]
    prio = []
    core_hit = []
    for s, r in zip(cands["symbol"], rf):
        if r is None:
            prio.append(10_000)
            core_hit.append(False)
            continue
        prio.append(core[r]["rank"].get(s, 10_000))
        core_hit.append(s in core[r]["kept"])
    c = cands.assign(_prio=prio, _core=core_hit).sort_values(["t_in", "_prio", "symbol"], kind="mergesort")
    open_out: list[int] = []
    take = []
    n_core = n_full = 0
    for t_in, t_out, is_core in zip(c["t_in"].to_numpy(), c["t_out"].to_numpy(), c["_core"].to_numpy()):
        if is_core:
            take.append(False)
            n_core += 1
            continue
        open_out = [x for x in open_out if x > t_in]
        if len(open_out) < slots:
            open_out.append(int(t_out))
            take.append(True)
        else:
            take.append(False)
            n_full += 1
    sel = c[np.array(take, bool)].drop(columns=["_core"]).reset_index(drop=True)
    return sel, {"skipped_core": n_core, "skipped_full": n_full, "candidates": int(len(c))}


# ───────────────────────── minute price lookup ─────────────────────────
class MinPx:
    def __init__(self, cut: str | None = None):
        self.cut = cut
        self._m = {}

    def arrays(self, s):
        if s not in self._m:
            if self.cut:
                md = C.minute(s)
                md = md[md["date"] <= pd.Timestamp(self.cut)]
                M = XE.minute_arrays(s, md) if len(md) else None
            else:
                M = XE.minute_arrays(s)
            self._m[s] = M
        return self._m[s]

    def last_close(self, s, t_ns, fallback):
        M = self.arrays(s)
        if M is None:
            return fallback
        i = int(np.searchsorted(M["mts"], t_ns, side="left")) - 1
        return float(M["mcl"][i]) if i >= 0 else fallback


# ───────────────────────── account simulation ─────────────────────────
def simulate_account(ctx: Ctx, wp: WeeklyPanel, weekly_targets: dict, labels: dict, trades: pd.DataFrame | None,
                     minpx: MinPx, core_cost=CORE_COST, nomargin=False) -> dict:
    """weekly_targets: {day index t: {wkey: weight}}; labels: {t: {wkey: 0 core | 1 sleeve}}.
    trades: selected intraday sleeve trades (symbol, t_in, t_out, entry_px, exit_px, ce, cx)."""
    nd = len(ctx.days)
    nk = len(wp.keys)
    D = np.zeros(nk)
    lab = np.zeros(nk, np.int8)
    cash = 1.0
    val_open = np.empty(nd)
    val_close = np.empty(nd)
    sl_val = np.zeros(nd)      # intraday sleeve marked value at close
    wk_sl_val = np.zeros(nd)   # weekly-sleeve (label 1) value at close
    cum_sl_pnl = np.zeros(nd)  # cumulative sleeve P&L (intraday + weekly label 1), at close
    cum_core_pnl = np.zeros(nd)
    turn_w = np.zeros(nd)      # weekly-book traded / V at that open
    turn_s = np.zeros(nd)      # intraday sleeve traded notional / V (entries + exits) per day
    n_entries = np.zeros(nd, int)
    min_cash_frac = np.inf
    pnl_s = 0.0
    pnl_c = 0.0
    prev_close_mark = np.zeros(nk)  # weekly holdings marked at previous close
    # events
    ev = []
    if trades is not None and len(trades):
        for j, r in enumerate(trades.itertuples(index=False)):
            ev.append((int(r.t_in), 1, j))
            if int(r.t_out) < np.iinfo(np.int64).max:
                ev.append((int(r.t_out), 0, j))
    ev.sort()  # exits (0) before entries (1) at the same minute
    ev_t = np.array([e[0] for e in ev], np.int64)
    pos = {}  # j -> (sym, shares, entry_px, outlay)
    if trades is not None and len(trades):
        a_sym = trades["symbol"].tolist()
        a_epx = trades["entry_px"].to_numpy(float)
        a_xpx = trades["exit_px"].to_numpy(float)
        a_ce = trades["ce"].to_numpy(float)
        a_cx = trades["cx"].to_numpy(float)
    ei = 0

    def sleeve_mark(t_ns):
        return sum(sh * minpx.last_close(sym, t_ns, epx) for sym, sh, epx, _ in pos.values())

    def process_until(limit_ns, weekly_value, t_idx):
        nonlocal ei, cash, pnl_s, min_cash_frac
        while ei < len(ev) and ev_t[ei] < limit_ns:
            t_ns, kind, j = ev[ei]
            V = cash + weekly_value + sleeve_mark(t_ns)
            if kind == 1:
                A = V / 7.0
                if nomargin:
                    A = max(0.0, min(A, cash))
                if A > 0:
                    sh = A / (a_epx[j] * (1 + a_ce[j]))
                    cash -= A
                    pos[j] = (a_sym[j], sh, a_epx[j], A)
                    turn_s[t_idx] += A / V
                    n_entries[t_idx] += 1
                    min_cash_frac = min(min_cash_frac, cash / V)
            else:
                if j in pos:
                    sym, sh, epx, A = pos.pop(j)
                    proceeds = sh * a_xpx[j] * (1 - a_cx[j])
                    cash += proceeds
                    pnl_s += proceeds - A
                    turn_s[t_idx] += proceeds / V
            ei += 1

    for t in range(nd):
        # phase a: events between previous close and this open (weekly books at previous close mark)
        process_until(ctx.open_ns[t], float(prev_close_mark.sum()), t)
        # open: drift weekly holdings
        if t > 0:
            g = D * wp.r_on[t]
            pnl_c += float(g[lab == 0].sum())
            pnl_s += float(g[lab == 1].sum())
            D = D + g
        sl_open = sleeve_mark(ctx.open_ns[t])
        V = cash + D.sum() + sl_open
        if t in weekly_targets:
            new = np.zeros(nk)
            newlab = np.zeros(nk, np.int8)
            for key, w in weekly_targets[t].items():
                new[wp.idx[key]] = w
                newlab[wp.idx[key]] = labels[t].get(key, 0)
            traded = np.abs(new * V - D)
            trw = float(traded.sum()) / V
            cost = core_cost * trw * V
            # cost attribution by traded share of each label
            if traded.sum() > 0:
                lab_any = np.where(new > 0, newlab, lab)
                share_s = float(traded[lab_any == 1].sum() / traded.sum())
            else:
                share_s = 0.0
            pnl_s -= cost * share_s
            pnl_c -= cost * (1 - share_s)
            Vn = V - cost
            Dn = new * Vn
            cash = cash + float(D.sum()) - float(Dn.sum()) - cost
            D, lab = Dn, newlab
            turn_w[t] = trw
            V = Vn
        val_open[t] = V
        # phase c: regular-hours events (weekly books at open value)
        process_until(ctx.close_ns[t], float(D.sum()), t)
        # close mark
        mark = D * (1 + wp.r_id[t])
        prev_close_mark = mark
        sl = sleeve_mark(ctx.close_ns[t])
        val_close[t] = cash + float(mark.sum()) + sl
        sl_val[t] = sl
        wk_sl_val[t] = float(mark[lab == 1].sum())
        unreal_s = sl - sum(A for _, _, _, A in pos.values())
        intr = D * wp.r_id[t]
        cum_sl_pnl[t] = pnl_s + unreal_s + float(intr[lab == 1].sum())
        cum_core_pnl[t] = pnl_c + float(intr[lab == 0].sum())
    return {"open": val_open, "close": val_close, "sleeve_val": sl_val + wk_sl_val, "cum_sleeve_pnl": cum_sl_pnl,
            "cum_core_pnl": cum_core_pnl, "turn_weekly": turn_w, "turn_sleeve": turn_s, "n_entries": n_entries,
            "min_cash_frac": float(min_cash_frac) if np.isfinite(min_cash_frac) else None}


# ───────────────────────── metrics ─────────────────────────
def window_metrics(days, sim, name):
    a, b = C.WINDOWS[name]
    d = np.asarray(days)
    idx = np.flatnonzero((d >= a) & (d <= b))
    if len(idx) == 0:
        return None
    i0, i1 = idx[0], idx[-1]
    close = sim["close"]
    start = 1.0 if i0 == 0 else close[i0 - 1]
    curve = np.r_[start, close[i0:i1 + 1]]
    out = {"ret": float(curve[-1] / curve[0] - 1), "mdd": float((curve / np.maximum.accumulate(curve) - 1).min())}
    if "sleeve_val" in sim:
        out["sleeve_exposure"] = float(np.mean(sim["sleeve_val"][i0:i1 + 1] / close[i0:i1 + 1]))
        prev = np.r_[start, close[i0:i1]]
        cs = sim["cum_sleeve_pnl"]
        cc = sim["cum_core_pnl"]
        ds = np.diff(np.r_[0.0 if i0 == 0 else cs[i0 - 1], cs[i0:i1 + 1]])
        dc = np.diff(np.r_[0.0 if i0 == 0 else cc[i0 - 1], cc[i0:i1 + 1]])
        out["sleeve_contrib"] = float(np.sum(ds / prev))
        out["core_contrib"] = float(np.sum(dc / prev))
        out["sleeve_trades"] = int(sim["n_entries"][i0:i1 + 1].sum())
        out["turnover_weekly"] = float(sim["turn_weekly"][i0:i1 + 1].sum())
        out["turnover_sleeve"] = float(sim["turn_sleeve"][i0:i1 + 1].sum())
    return out


def all_windows(days, sim):
    return {w: window_metrics(days, sim, w) for w in C.WINDOWS}
