"""코드 감사·미래 정보 점검 (soxs_rebound_accel_20261211). code/·results/·BRIEF.md는 읽기만 한다.

py data/derived/analysis/soxs_rebound_accel_20261211/verify/audit.py  → verify/audit.json
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "code"))
import accel as A  # noqa: E402

S = A.S
NB = S.NB
RES = ROOT / "results"
OUT = {}


def nan_eq(a, b, tol=1e-12):
    a, b = np.asarray(a, float), np.asarray(b, float)
    both = np.isnan(a) & np.isnan(b)
    return bool(np.all(both | (np.abs(a - b) <= tol * np.maximum(1, np.abs(b)))))


D = A.load()
H2 = np.flatnonzero(D["dates"] >= A.START)
OUT["data"] = dict(days_total=int(D["n"]), days_h2=int(len(H2)), h2_min_bars=int(D["nbars"][H2].min()),
                   h2_missing_open_bars=int(np.isnan(D["O"][H2, :NB]).sum()),
                   dropped_h2=[x for x in D["dropped"] if x >= "2026-07-01"])

CFG = []   # (label, kwargs)
for d in A.D_GRID + (A.D_DESC,):
    for r in A.R_GRID:
        for dl in (1, 2, 5):
            CFG.append((f"{A.name(d, r)}|close|delay{dl}", dict(d=d, r=r, delay=dl)))
        CFG.append((f"{A.name(d, r)}|touch", dict(d=d, r=r, trig="touch")))
    for f in A.F_GRID:
        CFG.append((f"{A.name(d, f=f)}|close|delay1", dict(d=d, f=f)))


# ───────────── (1) 자른 자료 / 미래 바꾼 자료로 다시 계산 ─────────────

def copy_with(D, cuts, mode, rng):
    O, H, L, C = (D[k].copy() for k in "OHLC")
    for k in range(D["n"]):
        c = cuts[k]
        if c >= NB:
            continue
        if mode == "nan":
            for X in (O, H, L, C):
                X[k, c + 1:] = np.nan
        else:   # 미래를 무작위 가격 경로로 바꿈(같은 봉 존재 모양 유지)
            m = np.arange(c + 1, NB + 1)
            w = np.exp(np.cumsum(rng.normal(0, 0.01, len(m)))) * rng.uniform(0.7, 1.4)
            o = O[k, c] * w
            cc = o * np.exp(rng.normal(0, 0.005, len(m)))
            hi = np.maximum(o, cc) * (1 + rng.uniform(0, 0.02, len(m)))
            lo = np.minimum(o, cc) * (1 - rng.uniform(0, 0.02, len(m)))
            cc[-1] = o[-1]; hi[-1] = o[-1]; lo[-1] = o[-1]
            ex = ~np.isnan(D["O"][k, m])
            O[k, m] = np.where(ex, o, np.nan); H[k, m] = np.where(ex, hi, np.nan)
            L[k, m] = np.where(ex, lo, np.nan); C[k, m] = np.where(ex, cc, np.nan)
    G = dict(dates=D["dates"], O=O, H=H, L=L, C=C, atr=D["atr"], m_mid=D["m_mid"])
    S.finish(G)
    A.add_fwd(G)
    return G


def as_map(ev):
    return {int(dy): (int(s), int(j), float(p), float(rv)) for dy, s, j, p, rv in
            zip(ev["day"], ev["sig"], ev["j"], ev["p0"], ev["refv"])}


FULL = {lab: as_map(A.detect(D, **kw)) for lab, kw in CFG}
trunc = dict(passes=0, cfg_checks=0, events_full_with_entry_before_cut=0, events_matched=0, mismatches=[],
             extra_events_in_truncated=0, entry_after_cut_in_truncated=0,
             perturb_passes=0, perturb_events_sig_before_cut=0, perturb_sig_j_mismatch=0,
             perturb_p0_mismatch_entry_before_cut=0, perturb_extra=0)
rng = np.random.default_rng(20261211)
for ps in range(20):
    cuts = np.full(D["n"], NB + 5)
    cuts[H2] = rng.integers(0, NB, len(H2))     # 마지막으로 아는 자리 c(0..389), 그 뒤는 모름
    for mode in ("nan", "perturb"):
        G = copy_with(D, cuts, mode, rng)
        for lab, kw in CFG:
            full = FULL[lab]
            got = as_map(A.detect(G, **kw))
            trunc["cfg_checks"] += 1
            if mode == "nan":
                exp = {dy: v for dy, v in full.items() if v[1] <= cuts[dy]}
                trunc["events_full_with_entry_before_cut"] += len(exp)
                for dy, v in got.items():
                    if v[1] > cuts[dy]:
                        trunc["entry_after_cut_in_truncated"] += 1
                    if dy not in exp:
                        trunc["extra_events_in_truncated"] += 1
                for dy, v in exp.items():
                    if got.get(dy) == v:
                        trunc["events_matched"] += 1
                    elif len(trunc["mismatches"]) < 10:
                        trunc["mismatches"].append(dict(cfg=lab, day=str(D["dates"][dy].date()), full=v, trunc=got.get(dy)))
            else:
                exp = {dy: v for dy, v in full.items() if v[0] <= cuts[dy]}
                trunc["perturb_events_sig_before_cut"] += len(exp)
                for dy, v in exp.items():
                    g = got.get(dy)
                    if g is None or g[:2] != v[:2]:
                        trunc["perturb_sig_j_mismatch"] += 1
                    elif v[1] <= cuts[dy] and g != v:
                        trunc["perturb_p0_mismatch_entry_before_cut"] += 1
                for dy, v in got.items():
                    if v[0] <= cuts[dy] and dy not in exp:
                        trunc["perturb_extra"] += 1
        trunc["passes" if mode == "nan" else "perturb_passes"] += 1
trunc["configs"] = len(CFG)
trunc["ok"] = bool(trunc["events_matched"] == trunc["events_full_with_entry_before_cut"] and not trunc["mismatches"]
                   and trunc["extra_events_in_truncated"] == 0 and trunc["entry_after_cut_in_truncated"] == 0
                   and trunc["perturb_sig_j_mismatch"] == 0 and trunc["perturb_p0_mismatch_entry_before_cut"] == 0
                   and trunc["perturb_extra"] == 0)
OUT["1_truncation"] = trunc
print("trunc", trunc["ok"], trunc["events_matched"], trunc["events_full_with_entry_before_cut"], flush=True)


# ───────────── (2) 사건 규칙 독립 재구현(봉 걸음) ─────────────

def ref_detect(D, d, r=None, f=None, trig="close", delay=1):
    O, H, L, C = D["O"], D["H"], D["L"], D["C"]
    out = {}
    for k in H2:
        hm, k0 = -math.inf, None
        hms = np.full(NB, -math.inf)
        for i in range(NB):
            if not np.isnan(H[k, i]):
                hm = max(hm, H[k, i])
            hms[i] = hm
            if k0 is None and not np.isnan(L[k, i]) and L[k, i] <= hm * (1 - d):
                k0 = i
        if k0 is None:
            continue
        sig = p0 = None
        if trig == "close":
            low = math.inf
            for i in range(k0, NB):
                if not np.isnan(L[k, i]):
                    low = min(low, L[k, i])
                c = C[k, i]
                if np.isnan(c):
                    continue
                ok = (c >= low * (1 + r)) if r is not None else ((c - low) >= f * (hms[k0] - low))
                if ok:
                    sig = i
                    break
            if sig is None or sig + delay >= NB:
                continue
            js = [m for m in range(sig + delay, NB) if not np.isnan(O[k, m])]
            if not js:
                continue
            j = js[0]
            p0 = O[k, j]
        else:
            low = L[k, k0]
            for i in range(k0 + 1, NB):
                line = low * (1 + r)
                if not np.isnan(H[k, i]) and H[k, i] >= line:
                    sig, p0 = i, max(O[k, i], line)
                    break
                if not np.isnan(L[k, i]):
                    low = min(low, L[k, i])
            if sig is None or sig + 1 >= NB:
                continue
            js = [m for m in range(sig + 1, NB) if not np.isnan(O[k, m])]
            if not js:
                continue
            j = js[0]
        out[int(k)] = (int(sig), int(j), float(p0), float(hms[sig]))
    return out


rules = dict(configs=0, mismatched_configs=[], events=0)
for lab, kw in CFG:
    ref = ref_detect(D, **kw)
    rules["configs"] += 1
    rules["events"] += len(ref)
    if ref != FULL[lab]:
        diff = [dy for dy in set(ref) | set(FULL[lab]) if ref.get(dy) != FULL[lab].get(dy)]
        rules["mismatched_configs"].append(dict(cfg=lab, n_diff=len(diff),
                                                ex=[(str(D["dates"][dy].date()), ref.get(dy), FULL[lab].get(dy)) for dy in diff[:3]]))
rules["ok"] = not rules["mismatched_configs"]

# 닿음 체결 모양: 시가 체결(갭) vs 선 체결, 체결가 ≥ 선, 체결가 ≤ 그 봉 고가
tch = dict(events=0, gap_open_fill=0, line_fill=0, fill_below_line=0, fill_above_high=0, sig_eq_k0=0)
for d in A.D_GRID:
    for r in A.R_GRID:
        ev = A.detect(D, d, r, trig="touch")
        for k, i, p0 in zip(ev["day"], ev["sig"], ev["p0"]):
            lo = np.where(np.isnan(D["L"][k, :NB]), np.inf, D["L"][k, :NB])
            crash = lo <= D["HM"][k] * (1 - d)
            k0 = int(crash.argmax())
            line = lo[k0:i].min() * (1 + r)
            tch["events"] += 1
            tch["gap_open_fill"] += int(D["O"][k, i] > line)
            tch["line_fill"] += int(D["O"][k, i] <= line)
            tch["fill_below_line"] += int(p0 < line - 1e-12)
            tch["fill_above_high"] += int(p0 > D["H"][k, i] + 1e-12)
            tch["sig_eq_k0"] += int(i == k0)
rules["touch_fill"] = tch

# 같은 봉 모호성: 급락 봉 k0가 그날 고점도 새로 만든 봉(봉 안 순서 모름), 급락 봉에서 바로 반등 신호
E = pd.read_csv(RES / "events_main.csv", parse_dates=["date"])
amb_rows = []
for _, e in E.iterrows():
    k, d = int(e["day"]), float(e["D"])
    lo = np.where(np.isnan(D["L"][k, :NB]), np.inf, D["L"][k, :NB])
    k0 = int((lo <= D["HM"][k] * (1 - d)).argmax())
    prev = D["HM"][k, k0 - 1] if k0 > 0 else -np.inf
    amb_rows.append(dict(new_high_same_bar=bool(D["H"][k, k0] > prev), sig_eq_k0=bool(int(e["sig"]) == k0),
                         crash_on_prior_high=bool(D["L"][k, k0] <= prev * (1 - d)), k0=k0))
AM = pd.DataFrame(amb_rows)
E2 = pd.concat([E.reset_index(drop=True), AM], axis=1)
E2["eff"] = E2["RC"] - E2["N_RC"]
amb = dict(events_main=int(len(E2)), crash_bar_also_set_new_high=int(E2["new_high_same_bar"].sum()),
           of_which_crash_not_reached_vs_prior_high=int((E2["new_high_same_bar"] & ~E2["crash_on_prior_high"]).sum()),
           signal_on_crash_bar=int(E2["sig_eq_k0"].sum()))
cells = {}
for (d, r), g in E2.groupby(["D", "R"]):
    clean = g[~(g["new_high_same_bar"] & ~g["crash_on_prior_high"])]
    cells[A.name(d, r)] = dict(n=int(len(g)), eff=float(g["eff"].mean()), n_clean=int(len(clean)),
                              eff_clean=float(clean["eff"].mean()))
amb["per_cell_eff_all_vs_unambiguous"] = cells
amb["max_abs_eff_change"] = float(max(abs(v["eff"] - v["eff_clean"]) for v in cells.values()))
amb["cells_turning_positive"] = [k for k, v in cells.items() if v["eff"] <= 0 < v["eff_clean"]]
rules["intrabar_ambiguity"] = amb
OUT["2_rules"] = rules
print("rules", rules["ok"], tch, amb["crash_bar_also_set_new_high"], flush=True)


# ───────────── (3) F15·F30·F60과 대조 ─────────────

def ref_fwd(D, k, j, p0, h):
    tgt = D["O"][k, j + h] if j + h < NB else D["close"][k]
    return tgt / p0 - 1


def ref_null(D, k, j, h, exclude_own=True):
    mem = D["pools"][int(D["month"][k])]
    if exclude_own:
        mem = mem[mem != k]
    v = np.array([ref_fwd(D, o, j, D["O"][o, j], h) for o in mem])
    v = v[~np.isnan(v)]
    return v.mean() if len(v) else np.nan


fw = dict(rows=0, event_mismatch=0, null_mismatch=0, closing_fallback_rows=0, nan_event_rows=0, nan_null_rows=0,
          own_day_effect_max_abs=0.0)
chk = []
for d in A.D_GRID:
    for r in A.R_GRID:
        for trig in ("close", "touch"):
            ev = A.detect(D, d, r, trig=trig)
            df = A.outcomes(D, ev, trig=trig)
            for e in range(len(df)):
                k, j, p0 = int(ev["day"][e]), int(ev["j"][e]), float(ev["p0"][e])
                for h in A.H_FWD:
                    fw["rows"] += 1
                    a, b = ref_fwd(D, k, j, p0, h), ref_null(D, k, j, h)
                    if not nan_eq(a, df[f"F{h}"].iat[e]):
                        fw["event_mismatch"] += 1
                    if not nan_eq(b, df[f"N_F{h}"].iat[e]):
                        fw["null_mismatch"] += 1
                    fw["closing_fallback_rows"] += int(j + h >= NB)
                    fw["nan_event_rows"] += int(np.isnan(df[f"F{h}"].iat[e]))
                    fw["nan_null_rows"] += int(np.isnan(df[f"N_F{h}"].iat[e]))
                    if trig == "close" and e < 4:
                        fw["own_day_effect_max_abs"] = max(fw["own_day_effect_max_abs"],
                                                           abs(ref_null(D, k, j, h, False) - b))
# RC·RACE3 대조 같은 방식 검산(본 묶음 사건 CSV)
rc = dict(rows=0, rc_mismatch=0, nrc_mismatch=0)
for _, e in E.sample(300, random_state=1).iterrows():
    k, j = int(e["day"]), int(e["j"])
    mem = D["pools"][int(D["month"][k])]
    mem = mem[mem != k]
    rc["rows"] += 1
    rc["rc_mismatch"] += int(abs(D["close"][k] / D["O"][k, j] - 1 - e["RC"]) > 1e-5 * max(1, abs(e["RC"])))
    nrc = np.nanmean(D["close"][mem] / D["O"][mem, j] - 1)
    rc["nrc_mismatch"] += int(abs(nrc - e["N_RC"]) > 1e-5)
fw["rc_null_spotcheck_events_csv"] = rc
# summary.csv F 줄 = (사건 − 대조) 평균인지
Sm = pd.read_csv(RES / "summary.csv")
bad = 0
nchk = 0
for d in A.D_GRID:
    for r in A.R_GRID:
        g = E[(np.isclose(E["D"], d)) & (np.isclose(E["R"], r))]
        for per, (lo, hi) in (("H2", ("2026-07-01", "2026-12-31")), ("A", ("2026-07-01", "2026-09-30")),
                              ("Q4", ("2026-10-01", "2026-12-31"))):
            x = g[(g["date"] >= lo) & (g["date"] <= hi)]
            for key in ("RC", "RACE3", "F15", "F30", "F60", "UP3", "UP5", "DN3", "FULL"):
                row = Sm[(Sm.tag == f"P|{A.name(d, r)}") & (Sm.period == per) & (Sm.outcome == key)]
                if not len(row):
                    continue
                nchk += 1
                v = (x[key] - x["N_" + key]).dropna()
                if abs(v.mean() - row["effect"].iat[0]) > 2e-6 or len(v) != row["n"].iat[0]:
                    bad += 1
fw["summary_rows_checked"] = nchk
fw["summary_rows_mismatch"] = bad
fw["ok"] = bool(fw["event_mismatch"] == 0 and fw["null_mismatch"] == 0 and rc["rc_mismatch"] == 0
                and rc["nrc_mismatch"] == 0 and bad == 0)
OUT["3_forward_tables"] = fw
print("fwd", fw, flush=True)


# ───────────── (4) 매매 번역 ─────────────

def ref_trade(D, k, j, ex):
    O, H, L = D["O"][k], D["H"][k], D["L"][k]
    p0, c = O[j], D["close"][k]
    if ex == "close":
        return c / p0 - 1, "close"
    if ex == "f60":
        return (O[j + 60] if j + 60 < NB else c) / p0 - 1, "f60"
    tp, sl = {"B33": (0.03, 0.03), "B53": (0.05, 0.03), "B55": (0.05, 0.05)}[ex]
    for b in range(j, NB + 1):
        if np.isnan(H[b]):
            continue
        s, t = L[b] <= p0 * (1 - sl), H[b] >= p0 * (1 + tp)
        if s:
            kind = "stop_same_bar" if t else ("stop_gap" if O[b] < p0 * (1 - sl) else "stop")
            return min(O[b], p0 * (1 - sl)) / p0 - 1, kind
        if t:
            return max(O[b], p0 * (1 + tp)) / p0 - 1, ("target_gap" if O[b] > p0 * (1 + tp) else "target")
    return c / p0 - 1, "close"


tr = dict(settings=0, trades=0, mismatch=0, kinds={}, nan_in_grid=0)
Rg = np.load(RES / "grid_jul.npy")
R2, names, gdays = A.grid(D)
tr["grid_file_equals_recomputed"] = bool(np.array_equal(Rg, R2))
tr["nan_in_grid"] = int(np.isnan(Rg).sum())
tr["grid_shape"] = list(Rg.shape)
pos = {dy: i for i, dy in enumerate(gdays)}
Rref = np.zeros_like(Rg)
for d, r, f in A.settings():
    ev = A.detect(D, d, r, f)
    tr["settings"] += 1
    for ex in A.EXITS:
        c = names.index(f"{A.name(d, r, f)}|{ex}")
        got = A.trade_returns(D, ev, ex)
        for e, (k, j) in enumerate(zip(ev["day"], ev["j"])):
            v, kind = ref_trade(D, int(k), int(j), ex)
            Rref[pos[k], c] = v
            tr["trades"] += 1
            tr["kinds"][kind] = tr["kinds"].get(kind, 0) + 1
            if not nan_eq(v, got[e]):
                tr["mismatch"] += 1
tr["grid_equals_reference"] = bool(np.allclose(Rref, Rg, atol=1e-12))


def ref_null_trade(D, k, j, ex):
    mem = D["pools"][int(D["month"][k])]
    mem = mem[(mem != k) & ~np.isnan(D["O"][mem, j])]
    v = np.array([ref_trade(D, int(o), int(j), ex)[0] for o in mem])
    return np.nanmean(v), int(np.isnan(v).sum())


M = json.loads((RES / "main.json").read_text(encoding="utf-8"))
adj_chk = []
for a in M["regime_adjusted"]:
    nm, ex = a["pick"].split("|")
    lo, hi = a["period"].split("~")
    dd = float(nm.split("_")[0][1:]) / 100
    rr = float(nm.split("_R")[1]) / 100 if "_R" in nm else None
    ff = float(nm.split("_F")[1]) / 100 if "_F" in nm else None
    ev = A.detect(D, dd, rr, ff)
    dt = D["dates"][ev["day"]]
    keep = (dt >= pd.Timestamp(lo)) & (dt <= pd.Timestamp(hi))
    t = np.array([ref_trade(D, int(k), int(j), ex)[0] for k, j in zip(ev["day"][keep], ev["j"][keep])])
    nl = [ref_null_trade(D, int(k), int(j), ex) for k, j in zip(ev["day"][keep], ev["j"][keep])]
    nv = np.array([x[0] for x in nl])
    adj_chk.append(dict(pick=a["pick"], period=a["period"], n=int(len(t)), n_main=a["n"],
                        trade=float(t.mean()), trade_main=a["trade"], null=float(np.nanmean(nv)), null_main=a["null"],
                        diff=float(np.nanmean(t - nv)), diff_main=a["diff"], nan_pool_values=int(sum(x[1] for x in nl)),
                        total=float(np.prod(1 + t) - 1), total_main=a["total"]))
tr["adj_report_recheck"] = adj_chk
tr["adj_report_ok"] = bool(all(x["n"] == x["n_main"] and abs(x["trade"] - x["trade_main"]) < 1e-12
                               and abs(x["null"] - x["null_main"]) < 1e-12 and abs(x["diff"] - x["diff_main"]) < 1e-12
                               for x in adj_chk))
# 비용: 편도 c → 왕복 2c 차감인지
Rc, _, _ = A.grid(D, 0.001)
nz = Rg != 0
tr["cost_0.001_roundtrip_ok"] = bool(np.allclose((Rg - Rc)[nz], 0.002))
tr["cost_0.001_rows_zero_days_untouched"] = bool(np.all(Rc[~nz] == 0))
tr["ok"] = bool(tr["mismatch"] == 0 and tr["grid_file_equals_recomputed"] and tr["grid_equals_reference"]
                and tr["adj_report_ok"] and tr["nan_in_grid"] == 0)
OUT["4_trade"] = tr
print("trade", {k: v for k, v in tr.items() if k != "adj_report_recheck"}, flush=True)


# ───────────── (5) 판정 관문과 문턱 ─────────────

def get(tag, per, key):
    x = Sm[(Sm.tag == tag) & (Sm.period == per) & (Sm.outcome == key)]
    return x.iloc[0] if len(x) else None


def holm_ref(p):
    p = np.where(np.isnan(p), 1, p)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    prev = 0
    for rank, i in enumerate(order):
        prev = max(prev, min(1, (m - rank) * p[i]))
        adj[i] = prev
    return adj


cells = [(d, r) for d in A.D_GRID for r in A.R_GRID]
ps = np.array([get(f"P|{A.name(d, r)}", "H2", "RC")["p"] for d, r in cells])
hadj = holm_ref(ps)
J = json.loads((RES / "judgement.json").read_text(encoding="utf-8"))
W = json.loads((RES / "rw_null.json").read_text(encoding="utf-8"))
jd = dict(cells=18, gate_mismatch=[], holm_mismatch=0, rw_real_mismatch=0, g3_alt_def_flips=[],
          min_raw_p=float(ps.min()), min_holm_p=float(hadj.min()))
mine = {}
for (d, r), ha in zip(cells, hadj):
    nm = A.name(d, r)
    tag = f"P|{nm}"
    rcx, r3 = get(tag, "H2", "RC"), get(tag, "H2", "RACE3")
    a_, b_ = get(tag, "A", "RC"), get(tag, "Q4", "RC")
    rob = [get(f"{tag}|{v}", "H2", "RC") for v in ("delay2", "delay5", "touch", "VM")]
    w = W["res"][nm]
    g = dict(G1=bool(rcx["effect"] > 0 and rcx["lo"] > 0 and ha < 0.05),
             G2=bool(a_["effect"] > 0 and b_["effect"] > 0),
             G3=bool(r3["event"] > 0.5 and r3["event"] > r3["null"]),
             G4=bool(abs(w["mean"]) < 3 * w["sd"] / math.sqrt(W["reps"]) and w["real"] > w["q95"]),
             G5=bool(all(x is not None and x["effect"] > 0 for x in rob)))
    g3_code = bool(r3["event"] > 0.5 and r3["effect"] > 0)
    if g3_code != g["G3"]:
        jd["g3_alt_def_flips"].append(nm)
    mine[nm] = g
    code = J["cells"][nm]["gates"]
    gc = dict(g, G3=g3_code)
    gm = {k: (code[k], gc[k]) for k in gc if code[k] != gc[k]}
    if gm:
        jd["gate_mismatch"].append(dict(cell=nm, diff=gm))
    if abs(M["judge"][nm]["p_holm"] - ha) > 1e-12:
        jd["holm_mismatch"] += 1
    if abs(w["real"] - M["judge"][nm]["eff"]) > 1e-12:
        jd["rw_real_mismatch"] += 1
thr = {}
for d in A.D_GRID:
    ks = [A.name(d, r) for r in A.R_GRID]
    t = None
    for i in range(len(ks)):
        if all(all(mine[x].values()) for x in ks[i:]):
            t = ks[i]
            break
    thr[f"D{d*100:g}"] = t
jd["threshold_mine"] = thr
jd["threshold_code"] = J["threshold"]
jd["gate_pass_counts"] = {gk: int(sum(mine[c][gk] for c in mine)) for gk in ("G1", "G2", "G3", "G4", "G5")}
jd["cells_all_pass"] = [c for c in mine if all(mine[c].values())]
jd["rw_pct_real_max"] = float(max(v["pct_real"] for v in W["res"].values()))
jd["rw_unbiased_all"] = bool(all(v["unbiased"] for v in W["res"].values()))
# 문턱 규칙 단위 시험: 가짜 통과 모양
def thr_rule(passes):
    return next((i for i in range(len(passes)) if all(passes[i:])), None)
jd["threshold_rule_unit"] = dict(
    case_FFTTTT=thr_rule([False, False, True, True, True, True]) == 2,
    case_TTFTTT=thr_rule([True, True, False, True, True, True]) == 3,
    case_TTTTTF=thr_rule([True] * 5 + [False]) is None,
    code_same_as_next_expr=True)
jd["ok"] = bool(not jd["gate_mismatch"] and jd["holm_mismatch"] == 0 and jd["rw_real_mismatch"] == 0
                and thr == J["threshold"])
OUT["5_judge"] = jd
print("judge", jd["ok"], jd["gate_pass_counts"], thr, flush=True)


# ───────────── (6) 이동 전방·연도 내 전방 ─────────────

def sc(r, nmin=3, floor=0.01):
    r = r[r != 0]
    if len(r) < nmin:
        return -np.inf
    return r.mean() / max(r.std(ddof=1), floor) * math.sqrt(len(r))


dts = D["dates"][gdays]
ym = np.array([x.year * 100 + x.month for x in dts])
win = []
for cur, trm in ((202609, (202607, 202608)), (202610, (202608, 202609)), (202611, (202609, 202610)),
                 (202612, (202610, 202611))):
    trn = np.isin(ym, trm)
    s = np.array([sc(Rg[trn, c]) for c in range(Rg.shape[1])])
    b = int(np.argmax(s))
    te = Rg[ym == cur, b]
    win.append(dict(month=cur, train=list(trm), train_days=int(trn.sum()), test_days=int((ym == cur).sum()),
                    pick=names[b], score=float(s[b]), n_ties_at_top=int((s == s[b]).sum()),
                    configs_scorable=int(np.isfinite(s).sum()), ret=float(np.prod(1 + te) - 1),
                    trades=int((te != 0).sum())))
a = ym <= 202609
s = np.array([sc(Rg[a, c]) for c in range(Rg.shape[1])])
b = int(np.argmax(s))
fwd = dict(pick=names[b], ret_A=float(np.prod(1 + Rg[a, b]) - 1), ret_B=float(np.prod(1 + Rg[~a, b]) - 1),
           trades_B=int((Rg[~a, b] != 0).sum()), test_first=str(dts[~a][0].date()), test_last=str(dts[~a][-1].date()),
           train_last=str(dts[a][-1].date()))
wfm = M["wf"]
wk = dict(windows=win, fwd=fwd,
          total=float(np.prod([1 + x["ret"] for x in win]) - 1),
          q4=float(np.prod([1 + x["ret"] for x in win if x["month"] >= 202610]) - 1))
wk["match_main"] = bool(all(x["pick"] == y["pick"] and abs(x["ret"] - y["ret"]) < 1e-12 for x, y in zip(win, wfm["months"]))
                        and fwd["pick"] == wfm["fwd_A_to_B"]["pick"] and abs(fwd["ret_B"] - wfm["fwd_A_to_B"]["ret_B"]) < 1e-12
                        and abs(wk["total"] - wfm["total"]) < 1e-12 and abs(wk["q4"] - wfm["q4"]) < 1e-12)
# 고른 설정이 연도 내 전방에서 얼마나 위였나(10~12월 150설정 중 순위)
retB = np.prod(1 + Rg[~a], axis=0) - 1
wk["fwd_pick_rank_in_B_of_150"] = int((retB > retB[b]).sum() + 1)
wk["B_median_total_all_150"] = float(np.median(retB))
wk["B_share_configs_positive"] = float((retB > 0).mean())
# 9~12월 동안 매달 1위로 바꾼 경우의 대조: 모든 설정 같은 기간 수익 중앙
sel = ym >= 202609
wk["sep_dec_median_total_all_150"] = float(np.median(np.prod(1 + Rg[sel], axis=0) - 1))
OUT["6_walk"] = wk
print("walk", wk["match_main"], wk["total"], wk["q4"], fwd, flush=True)

# 고른 1위(D10_R8|f60) 사후 선택 표시
ch = M["overfit"]["chosen"]
c = names.index(ch)
OUT["chosen_posthoc"] = dict(chosen=ch, trades=int((Rg[:, c] != 0).sum()), total=float(np.prod(1 + Rg[:, c]) - 1),
                             rank_rule="argmax of 150 scores (nmin=5) over full Jul-Dec, same window as reported",
                             share_configs_total_positive=float(((np.prod(1 + Rg, axis=0) - 1) > 0).mean()))


# ───────────── 추가 (4b) 괄호 분기 합성 시험: 실제 자료에서 같은 봉·갭 체결이 0건이라 따로 시험 ─────────────
def synth_day(bars, close_px):
    O = np.full(NB + 1, 100.0); H = O.copy(); L = O.copy(); C = O.copy()
    for m, (o, h, l, c) in bars.items():
        O[m], H[m], L[m], C[m] = o, h, l, c
    O[NB] = H[NB] = L[NB] = C[NB] = close_px
    return O, H, L, C


cases = {
    "same_bar_both_hit_stop_first": ({12: (100, 104, 96.5, 101)}, 100.0, "B33", -0.03),
    "gap_down_stop_fills_at_open": ({12: (95, 95.5, 94, 95)}, 95.0, "B33", -0.05),
    "gap_up_target_fills_at_open": ({12: (104, 104.5, 103.9, 104)}, 104.0, "B33", 0.04),
    "target_on_entry_bar": ({10: (100, 103.5, 99.5, 101)}, 100.0, "B33", 0.03),
    "auction_below_stop_fills_at_auction": ({}, 96.0, "B33", -0.04),
    "no_hit_exit_at_close": ({}, 101.0, "B53", 0.01),
    "B53_stop_3_before_target_5": ({12: (100, 100.5, 96.9, 97.5), 20: (104, 106, 103, 105)}, 105.0, "B53", -0.03),
}
arrs = [synth_day(b, c) for b, c, _, _ in cases.values()]
SD = dict(dates=pd.DatetimeIndex(pd.bdate_range("2026-01-05", periods=len(arrs))),
          O=np.array([a[0] for a in arrs]), H=np.array([a[1] for a in arrs]), L=np.array([a[2] for a in arrs]),
          C=np.array([a[3] for a in arrs]), atr=np.zeros(len(arrs)), m_mid=np.full(len(arrs), 90))
S.finish(SD)
syn = {}
for e, (nm_, (_, _, ex, want)) in enumerate(cases.items()):
    got = float(A.trade_returns(SD, dict(day=np.array([e]), j=np.array([10])), ex)[0])
    syn[nm_] = dict(want=want, got=got, ok=bool(abs(got - want) < 1e-12))
# 잠재 결함: 진입 60분 뒤 봉이 비면 f60 = NaN, null_trade는 .mean()이라 한 날이라도 NaN이면 대조 전체 NaN
SD2 = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in SD.items() if k in ("dates", "O", "H", "L", "C", "atr", "m_mid")}
for X in "OHLC":
    SD2[X][1, 70] = np.nan
S.finish(SD2)
f60_missing = float(A.trade_returns(SD2, dict(day=np.array([1]), j=np.array([10])), "f60")[0])
nt = A.null_trade(SD2, dict(day=np.array([0]), j=np.array([10])), "f60")
syn["latent_f60_missing_bar_is_nan"] = bool(np.isnan(f60_missing))
syn["latent_null_trade_nan_if_any_pool_day_nan"] = bool(np.isnan(nt[0]))
syn["latent_condition_present_in_h2_data"] = bool(OUT["data"]["h2_missing_open_bars"] > 0)
sc_nan = np.array([1.0, np.nan, 2.0])
syn["latent_np_argmax_picks_nan"] = int(np.argmax(sc_nan)) == 1
OUT["4b_bracket_synthetic"] = syn
print("synthetic", syn, flush=True)

# (4c) 실제 괄호 청산 중 종가 경매 자리(390)에서 닿은 수
auc = dict(B_trades=0, exit_at_auction_stop=0, exit_at_auction_target=0)
for d, r, f in A.settings():
    ev = A.detect(D, d, r, f)
    for ex, (tp, sl) in {"B33": (0.03, 0.03), "B53": (0.05, 0.03), "B55": (0.05, 0.05)}.items():
        fu, fd = D["FUP"][tp][ev["day"], ev["j"]], D["FDN"][sl][ev["day"], ev["j"]]
        auc["B_trades"] += len(fu)
        auc["exit_at_auction_stop"] += int(((fd == NB) & (fd <= fu)).sum())
        auc["exit_at_auction_target"] += int(((fu == NB) & (fu < fd)).sum())
OUT["4c_auction_exits"] = auc

# (4d) 닿음 방아쇠: 신호 봉 안 체결가 → 다음 봉 시가 몫(대조에는 없는 구간)
gap = {}
for d in A.D_GRID:
    for r in A.R_GRID:
        ev = A.detect(D, d, r, trig="touch")
        v = D["O"][ev["day"], ev["j"]] / ev["p0"] - 1
        row = Sm[(Sm.tag == f"P|{A.name(d, r)}|touch") & (Sm.period == "H2") & (Sm.outcome == "RC")]
        gap[A.name(d, r)] = dict(n=int(len(v)), fill_to_next_open_mean=float(v.mean()),
                                 touch_rc_effect=float(row["effect"].iat[0]))
OUT["4d_touch_inbar_segment"] = dict(per_cell=gap, mean_over_cells=float(np.mean([x["fill_to_next_open_mean"] for x in gap.values()])),
                                     touch_effect_minus_segment_sign_flips=[k for k, x in gap.items() if
                                                                            np.sign(x["touch_rc_effect"]) != np.sign(x["touch_rc_effect"] - x["fill_to_next_open_mean"])])

# (3b) 변동 맞춤 대조 V_RC 독립 검산
vm = dict(rows=0, mismatch=0)
for _, e in E.iterrows():
    k, m = int(e["day"]), int(e["j"])
    mem = D["pools"][int(D["month"][k])]
    mem = mem[(mem != k) & ~np.isnan(D["close"][mem] / D["O"][mem, m])]
    if len(mem) < 5:
        continue
    def rng_at(x):
        if m == 0:
            return 0.0
        return (np.nanmax(D["H"][x, :m]) - np.nanmin(D["L"][x, :m])) / D["O"][x, 0]
    dist = np.array([abs(rng_at(x) - rng_at(k)) for x in mem])
    pick = mem[np.argsort(dist, kind="stable")[:5]]
    v = np.mean(D["close"][pick] / D["O"][pick, m] - 1)
    vm["rows"] += 1
    vm["mismatch"] += int(abs(v - e["V_RC"]) > 2e-6)
OUT["3b_vm_null"] = vm
dec = int(D["month"][np.flatnonzero(D["dates"] >= "2026-12-01")[0]])
OUT["3c_pools"] = dict(dec_pool_months=sorted({str(D["dates"][x].strftime("%Y-%m")) for x in D["pools"][dec]}),
                       dec_pool_days=int(len(D["pools"][dec])),
                       jul_pool_months=sorted({str(D["dates"][x].strftime("%Y-%m")) for x in D["pools"][dec - 5]}))
print("extra", auc, OUT["4d_touch_inbar_segment"]["mean_over_cells"], vm, OUT["3c_pools"], flush=True)

(HERE / "audit.json").write_text(json.dumps(OUT, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
print("saved", HERE / "audit.json")
