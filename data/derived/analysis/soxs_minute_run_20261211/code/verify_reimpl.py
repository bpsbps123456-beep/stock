"""Independent reimplementation of the SOXS 1/2/3-minute pattern backtest (BRIEF.md only).

Written without reading engine.py / grid.py / finalists.py. Rebuilds bars, atoms,
SOXX regime, entries and exits from the raw parquet, reproduces verify/targets.json
and compares trade by trade with verify/trades_<NAME>.csv.

Variant switches (CLI, for diagnosing differences):
  --gap-mode {start,end}    30-min gap measured start-to-start or end-to-start
  --cnt-partial             CNT allowed before N bars exist in the segment
  --entry-window-le         entry bar start - t <= 5 min (default < 5 min)
  --clean-skip-next         a cleaned 04:00 bar does not cancel the entry; next bar used
  --regime-prevday          regime uses last session whose ET date < trigger ET date
  --stale-strict            other-TF state must be < 30 min old (default <= 30)
"""
import argparse
import json
import os
import re
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "cache")
VERIFY = os.path.join(ROOT, "verify")

MIN = 60  # seconds
CLEAN_CUTOFF = pd.Timestamp("2026-12-06 20:00", tz="America/New_York").tz_convert("UTC")
DATA_END = pd.Timestamp("2026-12-09 20:00", tz="America/New_York").tz_convert("UTC")
TRIG_START = pd.Timestamp("2026-01-02 00:00", tz="America/New_York").tz_convert("UTC")


def ts_sec(series):
    return (series.astype("datetime64[us, UTC]").astype("int64") // 1_000_000).to_numpy()


def load_1m(sym):
    d = pd.read_parquet(os.path.join(CACHE, f"m1_{sym}.parquet"),
                        columns=["start", "open", "high", "low", "close", "feed"])
    d = d.sort_values("start").reset_index(drop=True)
    s = ts_sec(d["start"])
    o = d["open"].to_numpy(np.float64).copy()
    h = d["high"].to_numpy(np.float64).copy()
    lo = d["low"].to_numpy(np.float64).copy()
    c = d["close"].to_numpy(np.float64).copy()
    et = d["start"].dt.tz_convert("America/New_York")
    is0400 = ((et.dt.hour == 4) & (et.dt.minute == 0)).to_numpy() & (d["feed"].to_numpy() == "sip")
    is0400 &= s < int(CLEAN_CUTOFF.timestamp())
    cleaned = np.zeros(len(d), bool)
    for i in np.nonzero(is0400)[0]:
        if i == 0:
            continue
        o[i] = c[i - 1]
        h[i] = max(o[i], c[i])
        lo[i] = min(o[i], c[i])
        cleaned[i] = True
    del d, et
    return dict(s=s, o=o, h=h, l=lo, c=c, cleaned=cleaned)


def resample(b, k):
    if k == 1:
        return dict(s=b["s"], e=b["s"] + MIN, o=b["o"], h=b["h"], l=b["l"], c=b["c"])
    # ET midnight is a multiple of 60 min from UTC midnight -> epoch-minute grid == ET grid for k=2,3
    key = (b["s"] // MIN) // k
    idx = np.r_[0, np.nonzero(np.diff(key))[0] + 1]
    last = np.r_[idx[1:] - 1, len(key) - 1]
    s = key[idx] * k * MIN
    return dict(s=s, e=s + k * MIN, o=b["o"][idx], h=np.maximum.reduceat(b["h"], idx),
                l=np.minimum.reduceat(b["l"], idx), c=b["c"][last])


def segments(bars, gap_mode):
    s, e = bars["s"], bars["e"]
    if gap_mode == "start":
        gap = np.r_[True, (s[1:] - s[:-1]) > 30 * MIN]
    else:
        gap = np.r_[True, (s[1:] - e[:-1]) > 30 * MIN]
    return np.cumsum(gap)


def atom_state(bars, seg, spec, cnt_partial):
    """spec: ('RUN', c, k) | ('CNT', c, m, N) | ('RISE', d, N, r). returns state bool array, event bool array"""
    o, c = bars["o"], bars["c"]
    n = len(c)
    color = np.where(c < o, -1, np.where(c > o, 1, 0))
    newseg = np.r_[True, seg[1:] != seg[:-1]]
    kind = spec[0]
    if kind == "RUN":
        want = -1 if spec[1] == "r" else 1
        k = spec[2]
        run = np.zeros(n, np.int64)
        r = 0
        for i in range(n):
            if newseg[i]:
                r = 0
            r = r + 1 if color[i] == want else 0
            run[i] = r
        state = run >= k
        event = run == k
        return state, event
    if kind == "CNT":
        want = -1 if spec[1] == "r" else 1
        m, N = spec[2], spec[3]
        isc = (color == want).astype(np.int64)
        cnt = np.zeros(n, np.int64)
        pos = np.zeros(n, np.int64)  # index within segment
        state = np.zeros(n, bool)
        p = 0
        for i in range(n):
            p = 0 if newseg[i] else p + 1
            pos[i] = p
        cs = np.cumsum(isc)
        for i in range(n):
            lo = max(i - N + 1, i - pos[i])
            cnt[i] = cs[i] - (cs[lo - 1] if lo > 0 else 0)
        full = pos >= N - 1
        state = cnt >= m
        if not cnt_partial:
            state &= full
    elif kind == "RISE":
        d, N, rr = spec[1], spec[2], spec[3]
        state = np.zeros(n, bool)
        pos = np.zeros(n, np.int64)
        p = 0
        for i in range(n):
            p = 0 if newseg[i] else p + 1
            pos[i] = p
        ok = pos >= N
        idx = np.arange(n)
        prev = np.where(ok, c[np.maximum(idx - N, 0)], np.nan)
        ret = c / prev - 1.0
        with np.errstate(invalid="ignore"):
            if d == "u":
                state = ok & (ret >= rr / 100.0)
            else:
                state = ok & (ret <= -rr / 100.0)
    else:
        raise ValueError(spec)
    prev_state = np.r_[False, state[:-1]] & ~newseg
    event = state & ~prev_state
    return state, event


ATOM_RE = re.compile(r"^(\d)m\.(RUN|CNT|RISE)\.(.+)$")


def parse_atom(a):
    m = ATOM_RE.match(a)
    tf, kind, rest = int(m.group(1)), m.group(2), m.group(3)
    if kind == "RUN":
        return tf, ("RUN", rest[0], int(rest[1:]))
    if kind == "CNT":
        mm, NN = rest[1:].split("/")
        return tf, ("CNT", rest[0], int(mm), int(NN))
    d = rest[0]
    N, r = rest[1:].split(".", 1)
    return tf, ("RISE", d, int(N), float(r.rstrip("%")))


def regime(soxx, sessions):
    """returns (close_time_sec array, below bool array) for each XNYS session with SOXX close."""
    s, o, c = soxx["s"], soxx["o"], soxx["c"]
    closes = []
    for ct in sessions:
        j = np.searchsorted(s, ct)
        if j < len(s) and s[j] == ct:
            closes.append(o[j])
        elif j > 0:
            closes.append(c[j - 1])
        else:
            closes.append(np.nan)
    closes = pd.Series(closes)
    ema = closes.ewm(span=20, adjust=False).mean()
    below = (closes < ema).to_numpy()
    return np.asarray(sessions), below, closes.to_numpy(), ema.to_numpy()


def kst_midnight_after(sec):
    kst = sec + 9 * 3600
    return (kst // 86400 + 1) * 86400 - 9 * 3600


def simulate(trig_t, ex, tp, sl, deadline, close_times, args):
    s, o, h, l, c, cleaned = ex["s"], ex["o"], ex["h"], ex["l"], ex["c"], ex["cleaned"]
    n = len(s)
    data_end = int(DATA_END.timestamp())
    trades = []
    last_exit_start = -1
    win = 5 * MIN
    for t in trig_t:
        j = np.searchsorted(s, t)
        if args.clean_skip_next:
            while j < n and cleaned[j]:
                j += 1
        if j >= n:
            continue
        st = s[j]
        if args.entry_window_le:
            if st - t > win:
                continue
        elif st - t >= win:
            continue
        if st <= last_exit_start:
            continue
        kh = ((st + 9 * 3600) % 86400) // 3600
        if kh < 8:
            continue
        if st >= data_end:
            continue
        if cleaned[j]:
            continue
        entry = o[j]
        tpx = entry * (1 + tp)
        trig_hi = tpx * 1.0002
        spx = entry * (1 - sl) if sl > 0 else -np.inf
        if deadline == "H60":
            D = min(st + 60 * MIN, kst_midnight_after(st))
        elif deadline == "KEND":
            D = kst_midnight_after(st)
        else:
            q = np.searchsorted(close_times, st, side="right")
            q += 0 if deadline == "C0" else 1
            D = close_times[q]
        exit_px = None
        kind = 0
        k = j
        while k < n and s[k] < D and s[k] < data_end:
            if sl > 0 and l[k] <= spx:
                exit_px, kind = min(o[k], spx), 2
                break
            if h[k] >= trig_hi:
                exit_px, kind = tpx, 1
                break
            k += 1
        flag_end = False
        if exit_px is None:
            if D > data_end and (k >= n or s[k] >= data_end):
                k = min(k, n) - 1
                exit_px, kind, flag_end = c[k], 0, True
            elif deadline in ("C0", "C1"):
                if k < n and s[k] == D:
                    exit_px = o[k]
                else:
                    k -= 1
                    exit_px = c[k]
            else:
                k -= 1
                exit_px = c[k]
        trades.append((st, s[k], entry, exit_px, exit_px / entry - 1, kind, int(t), flag_end))
        last_exit_start = s[k]
    return trades


def fmt(sec):
    return pd.Timestamp(int(sec), unit="s", tz="UTC").strftime("%Y-%m-%d %H:%M")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gap-mode", default="start", choices=["start", "end"])
    ap.add_argument("--cnt-partial", action="store_true")
    ap.add_argument("--entry-window-le", action="store_true")
    ap.add_argument("--clean-skip-next", action="store_true")
    ap.add_argument("--regime-prevday", action="store_true")
    ap.add_argument("--stale-strict", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--out", default="reimpl_summary.json")
    ap.add_argument("--dump-trades", action="store_true")
    args = ap.parse_args()

    targets = json.load(open(os.path.join(VERIFY, "targets.json"), encoding="utf-8"))
    if args.only:
        targets = {k: v for k, v in targets.items() if k in args.only.split(",")}

    soxs1 = load_1m("SOXS")
    tfbars = {1: resample(soxs1, 1), 2: resample(soxs1, 2), 3: resample(soxs1, 3)}
    segs = {k: segments(v, args.gap_mode) for k, v in tfbars.items()}

    import exchange_calendars as xc
    cal = xc.get_calendar("XNYS")
    sched = cal.schedule.loc["2024-11-01":"2027-01-31"]
    close_times = np.array([int(pd.Timestamp(x).timestamp()) for x in sched["close"]], dtype=np.int64)
    session_dates = np.array([pd.Timestamp(x).date() for x in sched.index])

    soxx = load_1m("SOXX")
    # sessions with data only
    mask_data = (close_times >= soxx["s"][0]) & (close_times <= soxx["s"][-1] + MIN)
    reg_ct, reg_below, reg_close, reg_ema = regime(soxx, close_times[mask_data])
    reg_dates = session_dates[mask_data]
    del soxx

    exec_cache = {}
    atom_cache = {}

    def get_atom(a):
        if a not in atom_cache:
            tf, spec = parse_atom(a)
            atom_cache[a] = (tf,) + atom_state(tfbars[tf], segs[tf], spec, args.cnt_partial)
        return atom_cache[a]

    trig_start = int(TRIG_START.timestamp())
    summary = {"variant": vars(args), "targets": {}}
    for name, tg in targets.items():
        tf, st_arr, ev = get_atom(tg["trigger"])
        tb = tfbars[tf]
        ii = np.nonzero(ev)[0]
        t = tb["e"][ii]
        keep = t >= trig_start
        ii, t = ii[keep], t[keep]
        ok = np.ones(len(ii), bool)
        for sa in tg["states"]:
            stf, sstate, _ = get_atom(sa)
            if stf == tf:
                ok &= sstate[ii]
            else:
                ob = tfbars[stf]
                jj = np.searchsorted(ob["e"], t, side="right") - 1
                valid = jj >= 0
                age = t - ob["e"][np.maximum(jj, 0)]
                valid &= (age < 30 * MIN) if args.stale_strict else (age <= 30 * MIN)
                ok &= valid & sstate[np.maximum(jj, 0)]
        if tg["context"] != "none":
            if args.regime_prevday:
                tdates = pd.to_datetime(t, unit="s", utc=True).tz_convert("America/New_York").date
                q = np.searchsorted(reg_dates, np.array(tdates), side="left") - 1
            else:
                q = np.searchsorted(reg_ct, t, side="right") - 1
            below = reg_below[q]
            ok &= below if tg["context"] == "SOXX_below_EMA20" else ~below
        trig_t = t[ok]
        sym = tg["exec_symbol"]
        if sym not in exec_cache:
            exec_cache.clear()
            exec_cache[sym] = soxs1 if sym == "SOXS" else load_1m(sym)
        ex = exec_cache[sym]
        trades = simulate(trig_t, ex, tg["tp"], tg["sl"], tg["deadline"], close_times, args)

        ref = pd.read_csv(os.path.join(VERIFY, f"trades_{name}.csv"))
        mine = pd.DataFrame(trades, columns=["entry_s", "exit_s", "entry_px", "exit_px", "ret", "kind", "trig_s", "data_end"])
        mine["entry_utc"] = mine.entry_s.map(fmt)
        mine["exit_utc"] = mine.exit_s.map(fmt)
        mine["trig_utc"] = mine.trig_s.map(fmt)
        if args.dump_trades:
            mine.drop(columns=["entry_s", "exit_s", "trig_s"]).to_csv(
                os.path.join(VERIFY, f"reimpl_trades_{name}.csv"), index=False)
        m = mine.merge(ref, on="entry_utc", how="outer", suffixes=("_me", "_ref"), indicator=True)
        both = m[m._merge == "both"]
        exit_match = int((both.exit_utc_me == both.exit_utc_ref).sum())
        kind_match = int((both.kind_me == both.kind_ref).sum())
        maxdiff = float((both.ret_me - both.ret_ref).abs().max()) if len(both) else None
        cum_me = float(np.prod(1 + mine.ret.to_numpy()) - 1) if len(mine) else 0.0
        cum_ref = float(np.prod(1 + ref.ret.to_numpy()) - 1) if len(ref) else 0.0
        # first differing trade in sequence
        first_diff = None
        nmin = min(len(mine), len(ref))
        for i in range(max(len(mine), len(ref))):
            a = mine.iloc[i] if i < len(mine) else None
            b = ref.iloc[i] if i < len(ref) else None
            if a is None or b is None or a.entry_utc != b.entry_utc or a.exit_utc != b.exit_utc \
                    or abs(a.ret - b.ret) > 1e-6:
                first_diff = {
                    "index": i,
                    "mine": None if a is None else {k: (v.item() if hasattr(v, "item") else v) for k, v in a[["entry_utc", "exit_utc", "trig_utc", "entry_px", "exit_px", "ret", "kind"]].items()},
                    "ref": None if b is None else {k: (v.item() if hasattr(v, "item") else v) for k, v in b.items()},
                }
                break
        res = {
            "text": tg["text"],
            "n_mine": int(len(mine)), "n_ref": int(len(ref)), "n_ref_targets_json": tg["n_trades_2026"],
            "entry_minutes_matched": int(len(both)),
            "only_mine": int((m._merge == "left_only").sum()), "only_ref": int((m._merge == "right_only").sum()),
            "exit_minutes_matched": exit_match, "kind_matched": kind_match,
            "max_abs_ret_diff_matched": maxdiff,
            "cum_mine": cum_me, "cum_ref": cum_ref, "cum_targets_json": tg["cum_2026"],
            "n_data_end_flag_mine": int(mine.data_end.sum()) if len(mine) else 0,
            "n_triggers_after_filters": int(len(trig_t)),
            "first_diff": first_diff,
        }
        summary["targets"][name] = res
        print(name, json.dumps({k: res[k] for k in ["n_mine", "n_ref", "entry_minutes_matched", "only_mine", "only_ref",
                                                    "exit_minutes_matched", "max_abs_ret_diff_matched", "cum_mine", "cum_ref"]}),
              flush=True)
        if first_diff:
            print("   first diff:", json.dumps(first_diff, default=str), flush=True)
    with open(os.path.join(VERIFY, args.out), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1, default=str)


if __name__ == "__main__":
    main()
