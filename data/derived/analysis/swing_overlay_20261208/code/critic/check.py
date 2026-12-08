"""Critic checks (2026-12-08): independent state machine, causality of indicators, HAC t for diag 3,
user-default robustness, finalist RSI85 events after 09-01. Prints only; writes critic/check.json."""
from __future__ import annotations
import importlib.util, json, os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
STUDY = os.path.dirname(CODE)
spec = importlib.util.spec_from_file_location("swing_run", os.path.join(CODE, "run.py"))
SR = importlib.util.module_from_spec(spec); spec.loader.exec_module(SR)
O, E = SR.O, SR.E

book = SR.load_book()
st = SR.setup(book)
days, T, m, k0 = st["days"], st["T"], st["m"], st["k0"]
cfgs = O.configs(); names = [c["name"] for c in cfgs]; ix = {n: i for i, n in enumerate(names)}
out = {}

# 1. independent state machine (explicit, per config)
def naive_Z(cfg):
    s, b = O.config_signals(cfg, st["lib"], slice(k0, None))
    it, reb = st["in_tgt"], st["reb"]
    Z = np.zeros((T, m), bool); sold = np.zeros(m, bool)
    for t in range(T):
        if t > 0:
            held_prev = it[t-1] & ~sold
            sell_prev = held_prev & s[t-1]
            buy_prev = sold & b[t-1]
            if reb[t]:
                if cfg["mode"] == "R1":
                    sold = sell_prev & it[t]
                else:
                    sold = ((sold & ~buy_prev) | sell_prev) & it[t]
            else:
                sold = ((sold & ~buy_prev) | sell_prev) & it[t]
        Z[t] = sold
    return Z
P = SR.run_configs(st, cfgs)
bad = [n for j, n in enumerate(names) if not np.array_equal(naive_Z(cfgs[j]), P["Z"][j])]
out["state_machine_mismatch"] = bad[:10]; out["state_machine_n_mismatch"] = len(bad)
print("state machine mismatches", len(bad))

# 2. causality: recompute indicators on closes truncated at several cut days, compare signals up to cut
closes = pd.DataFrame({key: (book.cls[book.ticker[key]] if book.ticker[key] in book.cls.columns
                             else pd.Series(np.nan, index=book.cls.index)) for key in st["panel"].keys}).reindex(book.days)
full = st["lib"]
caus = {}
for cut in ("2026-03-13", "2026-06-26", "2026-09-04", "2026-11-25"):
    kc = book.days.index(cut)
    tr = closes.copy(); tr.iloc[kc+1:] = np.nan
    lib2 = O.signal_library(O.indicator_panel(tr, book.days))
    diff = 0
    for a, b in zip(full, lib2):
        for key in a:
            # on the cut day itself the weekly mask may differ only if the cut is a week end (book end logic)
            diff += int((a[key][:kc] != b[key][:kc]).sum())
    caus[cut] = diff
out["causality_signal_diffs_before_cut"] = caus
print("causality", caus)

# 3. finalist / RSI85 held name-days by window
rsi = full[0]["RSI85"][k0:] & st["in_tgt"]
dd = np.asarray(days)
out["RSI85_held_days"] = {w: int(rsi[(dd >= a) & (dd <= b)].sum()) for w, (a, b) in O.WIN.items()}
print("RSI85 held days", out["RSI85_held_days"])
Zf = P["Z"][ix["A_RSI85_E5y0_R1"]]
out["finalist_zero_days_by_win"] = {w: int(Zf[(dd >= a) & (dd <= b)].sum()) for w, (a, b) in O.WIN.items()}

# 4. HAC t for diag 3 (date-cluster series, Newey-West lag h-1 on the session-indexed series incl. zeros-free)
def nw_t(x, lag):
    x = np.asarray(x, float); n = len(x); mu = x.mean(); e = x - mu
    g0 = (e @ e) / n; s = g0
    for L in range(1, lag + 1):
        if L >= n: break
        s += 2 * (1 - L / (lag + 1)) * (e[L:] @ e[:-L]) / n
    return mu / np.sqrt(s / n) if s > 0 else None
o = st["panel"].o
F = {}
for h in (5, 10):
    f = np.full((T, m), np.nan)
    for t in range(T):
        a, b = k0 + t + 1, k0 + t + 1 + h
        if b < len(book.days):
            with np.errstate(divide="ignore", invalid="ignore"):
                f[t] = o[b] / o[a] - 1
    F[h] = f
hac = {}
held = st["in_tgt"]
for s in SR.DIAG3:
    sig = full[0][s][k0:] & held
    hac[s] = {}
    for w in ("Y26", "SEL", "CONF", "H2"):
        a, b = O.WIN[w]; inw = ((dd >= a) & (dd <= b))[:, None]
        for h in (5, 10):
            f = F[h]; ok = np.isfinite(f)
            ev = sig & inw & ok; non = held & ~full[0][s][k0:] & inw & ok
            base_i = np.array([f[non[:, i], i].mean() if non[:, i].any() else np.nan for i in range(m)])
            use = ev & np.isfinite(base_i)[None, :]
            tt, ii = np.nonzero(use)
            if len(tt) < 3:
                continue
            exv = f[tt, ii] - base_i[ii]
            ser = pd.Series(exv).groupby(tt).mean()
            # weekly non-overlap: ISO-week mean of date means
            wk = pd.Series(ser.values, index=[pd.Timestamp(days[t]).isocalendar()[:2] for t in ser.index]).groupby(level=0).mean()
            naive = ser.mean() / (ser.std(ddof=1) / np.sqrt(len(ser))) if len(ser) > 1 else None
            hac[s][f"{w}_h{h}"] = {"n_ev": int(len(exv)), "n_dates": int(len(ser)), "mean_event": float(exv.mean()),
                                   "mean_date": float(ser.mean()), "t_date_naive": None if naive is None else float(naive),
                                   "t_date_NW": None if len(ser) < 3 else float(nw_t(ser.values, h - 1)),
                                   "t_week_NW": None if len(wk) < 3 else float(nw_t(wk.values, 2 if h == 10 else 1)),
                                   "n_weeks": int(len(wk))}
out["diag3_hac"] = hac
for s in SR.DIAG3:
    print(s, {k: (round(v["mean_event"]*100, 2), round(v["mean_date"]*100, 2), None if v["t_date_naive"] is None else round(v["t_date_naive"], 2),
                  None if v["t_date_NW"] is None else round(v["t_date_NW"], 2), None if v["t_week_NW"] is None else round(v["t_week_NW"], 2), v["n_ev"])
              for k, v in hac[s].items() if k.startswith(("Y26", "SEL"))})

# 5. user default robustness
ud = "A_E20x15_E20y0_R2"; j = ix[ud]
p = SR.run_configs(st, [cfgs[j]], keep_W=True)
Zu = p["Z"][0]
base10 = st["base"]["10bp"]["close"]
def excess(Z, w, cost=0.001):
    pp = O.batch_path(st["r_on"], st["r_id"], st["reb"], st["tgt_vec"], st["Wb"], st["in_tgt"], Z[None])
    _, c = O.price_path(pp, cost)
    b = st["base"][{0.0: "0bp", 0.001: "10bp", 0.0025: "25bp"}[cost]]["close"]
    return float(O.win_ret(days, c[0], w) - O.win_ret(days, b, w)), c[0]
sym = lambda i: book.ticker[st["panel"].keys[i]]
# CONF sells list
sells = []
for t in range(1, T):
    for i in np.flatnonzero(Zu[t] & ~Zu[t-1]):
        sells.append((days[t], sym(i)))
out["user_default_sells_from_0701"] = [x for x in sells if x[0] >= "2026-07-01"]
print("user default sells since 07-01", out["user_default_sells_from_0701"])
rob = {}
for w in ("CONF", "Q", "H2", "NOV"):
    rob[w] = {"excess_10bp": excess(Zu, w)[0], "excess_25bp": excess(Zu, w, 0.0025)[0]}
    # drop each name's overlay, find worst-case excess
    per = {}
    for i in np.flatnonzero(Zu[(dd >= O.WIN[w][0]) & (dd <= O.WIN[w][1])].any(0)):
        Z2 = Zu.copy(); Z2[:, i] = False
        per[sym(i)] = excess(Z2, w)[0]
    rob[w]["drop_one_name"] = per
    # drop top-2 contributors (by drop effect)
    worst = sorted(per, key=per.get)[:2]
    Z3 = Zu.copy()
    for s_ in worst:
        Z3[:, [k for k in range(m) if sym(k) == s_]] = False
    rob[w]["drop_two_worst"] = (worst, excess(Z3, w)[0])
out["user_default_robust"] = rob
print(json.dumps(rob, indent=0, default=str)[:3000])

# combined: drop DELL and top-3 weeks (CONF)
pdl = Zu.copy(); pdl[:, [k for k in range(m) if sym(k) == "DELL"]] = False
_, cdl = excess(pdl, "CONF")
dec_t = list(np.flatnonzero(st["reb"]))
per_ = SR.periods(days, dec_t, "CONF")
rv = np.array([SR.close_at(cdl, b_) / SR.close_at(cdl, a_) - 1 for a_, b_ in per_])
rb = np.array([SR.close_at(base10, b_) / SR.close_at(base10, a_) - 1 for a_, b_ in per_])
d = rv - rb; top = np.argsort(-d)[:3]; rv[top] = rb[top]
out["user_default_CONF_drop_DELL_and_top3_weeks"] = float(np.prod(1 + rv) - np.prod(1 + rb))
d_all = d
out["user_default_CONF_weekly_diffs_after_DELL"] = [round(float(x), 4) for x in d_all]
print("drop DELL + top3 weeks", out["user_default_CONF_drop_DELL_and_top3_weeks"])

# 6. how many of 696 pass c1-c3 style (c1 & beat ctl) in CONF+Q: multiple-comparison context
M = {}
ret = lambda w: O.win_ret(days, P["close_10bp"], w)
b_inv, b_invc = st["base"]["0bp"]["invested"], st["base"]["0bp"]["invested_close"]
ctl = O.control(st["base"]["10bp"]["value"], base10, b_inv, b_invc, P["inv"], P["inv_close"])
c1 = np.ones(len(names), bool)
for w in ("CONF", "Q"):
    r = ret(w); c = O.win_ret(days, ctl, w); b = O.win_ret(days, base10, w)
    c1 &= (r > b + 1e-12) & (r > c + 1e-12)
out["n_configs_pass_c1"] = int(c1.sum())
sel = ret("SEL"); bsel = O.win_ret(days, base10, "SEL")
out["n_pass_c1_and_SEL_ge_BASE"] = int((c1 & (sel >= bsel)).sum())
out["pass_c1_and_SEL_ge_BASE"] = [(names[k], round(float(sel[k]) * 100, 1)) for k in np.flatnonzero(c1 & (sel >= bsel))][:20]
print("c1 pass", out["n_configs_pass_c1"], "and SEL>=BASE", out["n_pass_c1_and_SEL_ge_BASE"], out["pass_c1_and_SEL_ge_BASE"])
# rank of user default within c1 passers by CONF
json.dump(out, open(os.path.join(HERE, "check.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
