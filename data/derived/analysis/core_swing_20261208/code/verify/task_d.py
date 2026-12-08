"""(d) A5 headline (core = K-slot-R N4, 1/7 each; 3 sleeve slots = user-rule 40-min EMA trades, sess reg, X1)
recomputed with an independent, simpler account simulator:
- candidate trades = my own engine (results/verify/my_trades_user_rule.parquet, reg X1, U_T members);
- slot rule = same as the A5 design text (entry-time order, ties by this week's residual rank then ticker; skip a
  name that is a core name in force; at most 3 open; an exit at the same minute frees the slot);
- sizing = 1/7 of the account value at the LAST DAILY MARK before the entry (previous close, or today's open if the
  entry is after 09:30), not an intraday minute mark;
- sleeve positions are marked with the last 1-minute close before the open / close from my own minute loader
  (a first version marked them with Yahoo daily prices; that exposed the SNDK split stitch, see task_f);
- session close = exchange close (13:00 ET on 2026-11-27).
Core weekly book: share ledger at the open, 0.10% one-way on traded value (as A1/A5)."""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vlib as V  # noqa: E402
import task_c as TC  # noqa: E402

C = V.C
A5 = os.path.join(C.RESULTS, "combo")
WINS = ("Y26", "SEL", "CONF", "Q", "JUL", "OCTNOV", "REB")
CID = "reg_L60_F10S25_B_d0.005_sNone_mhNone_X1"
INF = np.iinfo(np.int64).max


def select(trades, dec_by_day, book, slots=3):
    reb_days = sorted(dec_by_day)
    t = trades.copy()
    t["in_day"] = V.ns_to_et(t["entry_fill"].to_numpy()).dt.strftime("%Y-%m-%d").to_numpy()
    prio, core = [], []
    for s, d in zip(t["symbol"], t["in_day"]):
        i = np.searchsorted(reb_days, d, side="right") - 1
        if i < 0:
            prio.append(10_000)
            core.append(False)
            continue
        dec = dec_by_day[reb_days[i]]
        rk = {book.ticker[k]: r for k, r in dec["rank"].items()}
        kept = {book.ticker[k] for k in dec["kslot4"]}
        prio.append(rk.get(s, 10_000))
        core.append(s in kept)
    t["prio"], t["core"] = prio, core
    t["t_in"] = t["entry_fill"].astype(np.int64)
    t["t_out"] = np.where(t["reason"] == "mtm", INF, t["exit_fill"].astype(np.int64))
    t = t.sort_values(["t_in", "prio", "symbol"], kind="mergesort").reset_index(drop=True)
    open_exits, take = [], []
    for r in t.itertuples():
        if r.core:
            take.append(False)
            continue
        open_exits = [x for x in open_exits if x > r.t_in]
        if len(open_exits) < slots:
            open_exits.append(r.t_out)
            take.append(True)
        else:
            take.append(False)
    return t[np.array(take, bool)].reset_index(drop=True), int(t["core"].sum()), int(len(t))


def mark(sym, t_ns, split_fix=False):
    M = V.load_minutes(sym, split_fix)
    i = int(np.searchsorted(M["ts"], t_ns, side="left")) - 1
    return float(M["c"][i])


def simulate(book, k0, dec, sel, core_cost=0.001, sleeve=True, split_fix=False):
    days = book.days[k0:]
    tk = book.ticker
    opn, cls = book.opn.ffill(), book.cls.ffill()
    open_ns = [V.et_naive_to_utc(d, 570) for d in days]
    close_ns = [V.et_naive_to_utc(d, V.HALF_DAYS.get(d, 960)) for d in days]
    ev = []
    if sleeve:
        for j, r in sel.iterrows():
            ev.append((int(r.t_in), 1, j))
            if r.t_out < INF:
                ev.append((int(r.t_out), 0, j))
    ev.sort()
    cash, core_sh, pos = 1.0, {}, {}
    last_mark = 1.0
    closes, n_ent, sleeve_val, cum_s = [], [], [], []
    realized = [0.0]
    e = 0

    def do_events(limit, ref_value, cnt):
        nonlocal e, cash
        while e < len(ev) and ev[e][0] < limit:
            _, kind, j = ev[e]
            r = sel.loc[j]
            if kind == 1:
                A = ref_value / 7.0
                pos[j] = (r.symbol, A / (r.entry_px * (1 + r.ce)), A)
                cash -= A
                cnt[0] += 1
            elif j in pos:
                sym, n, A = pos.pop(j)
                cash += n * r.exit_px * (1 - r.cx)
                realized[0] += n * r.exit_px * (1 - r.cx) - A
            e += 1

    for i, k in enumerate(range(k0, len(book.days))):
        cnt = [0]
        do_events(open_ns[i], last_mark, cnt)
        po = lambda s: float(opn[s].iloc[k])  # noqa: E731
        pc = lambda s: float(cls[s].iloc[k])  # noqa: E731
        v_open = cash + sum(n * po(tk[x]) for x, n in core_sh.items()) + sum(n * mark(s, open_ns[i], split_fix) for s, n, _ in pos.values())
        if k in dec:
            tgt = dec[k]["kslot4"]
            old = {x: n * po(tk[x]) for x, n in core_sh.items()}
            new = {x: w * v_open for x, w in tgt.items()}
            fee = core_cost * sum(abs(new.get(x, 0) - old.get(x, 0)) for x in set(old) | set(new))
            v_open -= fee
            new = {x: w * v_open for x, w in tgt.items()}
            cash = cash + sum(old.values()) - sum(new.values()) - fee
            core_sh = {x: v / po(tk[x]) for x, v in new.items()}
        do_events(close_ns[i], v_open, cnt)
        sv = sum(n * mark(s, close_ns[i], split_fix) for s, n, _ in pos.values())
        cum_s.append(realized[0] + sv - sum(a for _, _, a in pos.values()))
        v_close = cash + sum(n * pc(tk[x]) for x, n in core_sh.items()) + sv
        closes.append(v_close)
        sleeve_val.append(sv / v_close)
        n_ent.append(cnt[0])
        last_mark = v_close
    simulate.cum_sleeve = np.array(cum_s)
    return days, np.array(closes), np.array(n_ent), np.array(sleeve_val)


def run_variant(book, k0, dec, dec_by_day, trades_file, split_fix):
    mine_tr = pd.read_parquet(os.path.join(V.OUT, trades_file))
    cand = mine_tr[mine_tr["config_id"] == CID].reset_index(drop=True)
    sel, n_core_skip, n_cand = select(cand, dec_by_day, book)
    days, cl, ne, sv = simulate(book, k0, dec, sel, split_fix=split_fix)
    return sel, days, cl, ne, sv


def main():
    book = TC.load("a1")
    k0, dec = TC.decisions(book)
    dec_by_day = {d["day"]: d for d in dec.values()}
    mine_tr = pd.read_parquet(os.path.join(V.OUT, "my_trades_user_rule.parquet"))
    cand = mine_tr[mine_tr["config_id"] == CID].reset_index(drop=True)
    sel, n_core_skip, n_cand = select(cand, dec_by_day, book)
    res = {"candidates": n_cand, "skipped_core": n_core_skip, "selected": int(len(sel))}
    # compare the selected trade list with A5's
    a5t = pd.read_csv(os.path.join(A5, "trades_N4R_S2reg.csv"))
    a5_keys = set(zip(a5t["symbol"], pd.DatetimeIndex(pd.to_datetime(a5t["entry_fill"], utc=True)).as_unit("ns").asi8))
    my_keys = set(zip(sel["symbol"], sel["t_in"]))
    res["selected_vs_a5"] = {"a5": len(a5_keys), "mine": len(my_keys), "common": len(a5_keys & my_keys),
                             "only_mine": sorted(f"{s} {V.ns_to_et([t]).iloc[0]}" for s, t in my_keys - a5_keys)[:10],
                             "only_a5": sorted(f"{s} {V.ns_to_et([t]).iloc[0]}" for s, t in a5_keys - my_keys)[:10]}
    out = {}
    for name, sleeve in (("N4R_S0", False), ("N4R_S2reg", True)):
        days, cl, ne, sv = simulate(book, k0, dec, sel, sleeve=sleeve)
        e = pd.read_csv(os.path.join(A5, f"equity_{name}.csv"))
        assert e["session"].tolist() == days
        ac = e["close"].to_numpy(float)
        out[name] = {"mine": {w: round(V.window_ret(days, cl, w)["ret"] * 100, 3) for w in WINS},
                     "a5": {w: round(V.window_ret(days, ac, w)["ret"] * 100, 3) for w in WINS},
                     "mine_mdd_Y26": round(V.window_ret(days, cl, "Y26")["mdd"] * 100, 2),
                     "a5_mdd_Y26": round(V.window_ret(days, ac, "Y26")["mdd"] * 100, 2),
                     "max_abs_close_rel_diff": float(np.max(np.abs(cl / ac - 1))),
                     "entries": int(ne.sum()), "mine_avg_sleeve_exposure_Y26": round(float(sv.mean()), 4)}
        if sleeve:
            # where do the curves part: daily rel diff path
            rel = cl / ac - 1
            out[name]["rel_diff_at"] = {d: round(float(rel[days.index(d)]) * 100, 3)
                                        for d in ("2026-03-31", "2026-06-30", "2026-08-31", "2026-09-04",
                                                  "2026-11-25", "2026-11-27", "2026-11-30", "2026-12-07")}
            cs = simulate.cum_sleeve
            for w in ("Y26", "CONF", "Q"):
                a, b = C.WINDOWS[w]
                idx = [i for i, d in enumerate(days) if a <= d <= b]
                i0, i1 = idx[0], idx[-1]
                prev = np.r_[1.0 if i0 == 0 else cl[i0 - 1], cl[i0:i1]]
                ds = np.diff(np.r_[0.0 if i0 == 0 else cs[i0 - 1], cs[i0:i1 + 1]])
                out[name][f"sleeve_contrib_{w}_pctp"] = round(float(np.sum(ds / prev)) * 100, 3)
            net = sel["net"].to_numpy()
            out[name]["trade_stats"] = {"n": int(len(sel)), "mean_net_pct": round(float(net.mean() * 100), 3),
                                        "median_net_pct": round(float(np.median(net) * 100), 3),
                                        "win_rate": round(float((net > 0).mean()), 3),
                                        "entry_outside_regular": round(float(sel["entry_ext"].mean()), 3),
                                        "exit_outside_regular": round(float(sel.loc[sel["reason"] != "mtm", "exit_ext"].mean()), 3)}
            # simple arithmetic check: sum of selected trade net returns x 1/7 (no compounding)
            ind = V.ns_to_et(sel["t_in"].to_numpy()).dt.strftime("%Y-%m-%d").to_numpy()
            for w in ("Y26", "CONF", "Q"):
                a, b = C.WINDOWS[w]
                k = (ind >= a) & (ind <= b)
                out[name][f"sum_net_over_7_{w}_pct"] = round(float(sel["net"][k].sum() / 7 * 100), 3)
                out[name][f"n_trades_{w}"] = int(k.sum())
                out[name][f"mean_net_{w}_pct"] = round(float(sel["net"][k].mean() * 100), 3)
    res["equity"] = out
    # SNDK split-fixed candidate trades (task_f output) through the same simulator
    fx = os.path.join(V.OUT, "my_trades_user_rule_sndkfix.parquet")
    if os.path.exists(fx):
        sel2, days, cl2, ne2, sv2 = run_variant(book, k0, dec, dec_by_day, "my_trades_user_rule_sndkfix.parquet", True)
        k2 = set(zip(sel2["symbol"], sel2["t_in"]))
        res["sndk_split_fixed"] = {
            "selected": int(len(sel2)), "selected_changed_vs_unfixed": len(k2 ^ my_keys),
            "mine": {w: round(V.window_ret(days, cl2, w)["ret"] * 100, 3) for w in WINS},
            "mdd_Y26": round(V.window_ret(days, cl2, "Y26")["mdd"] * 100, 2),
            "sndk_trades": int((sel2["symbol"] == "SNDK").sum()),
            "mean_net_pct": round(float(sel2["net"].mean() * 100), 3)}
    with open(os.path.join(V.OUT, "task_d.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=str)
    print(json.dumps(res, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
