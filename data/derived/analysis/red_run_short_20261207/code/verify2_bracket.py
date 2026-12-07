"""반박 검증 — 브래킷(손절·목표) 체결 현실성 (2026-12-07, 대전제 후속 연구).

R1 SOXL>SOXS close kst k=2 reg.ema20.close SL5TP5|C1, R2 SOXX>SOXS break free k=5 reg.ema5.close SL0TP5|C2 를
engine._simulate 를 그대로 옮긴 파이썬 재현기(플래그 끄면 엔진과 같은 값)로 다음 조건에서 다시 잰다.
 a 야간(BOATS 20:00~04:00 ET)과 04:00 봉에서 손절·목표 미체결 → 04:05 봉 시가에서 갭 판정 후 이어서
 b 손절 = 시장가, 손절가를 건드린 5분봉의 다음 5분봉 시가(시가가 이미 손절가 아래면 그 시가)
 c 목표 지정가는 고가 ≥ 목표가×(1+반 호가×2) 일 때만
 d 한 5분봉에서 손절·목표 둘 다 닿으면 Alpaca SIP 1분봉으로 순서 확인(1분봉 안 둘 다면 손절 먼저)
 e 진입 지연 +5·+10분 (신호 시각 + 지연 이후 첫 5분봉 시가)
 f 비용(반 호가) 3배
 h 진입 봉 자체도 손절·목표 확인(엔진은 진입 다음 봉부터)
 g 위를 모두(a b c d e10 f h)
결과: ../regime/verify2_bracket.json, verify2_bracket.csv, verify2_bracket_phase.csv, verify2_bracket_trades.csv
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import sys

import numpy as np
import pandas as pd

import atoms_regime as AR
import engine as E
import scan as S

OUT = E.ROOT / "regime"
ONE_DIR = E.CACHE / "verify2_1m"
CANDS = {
    "R1": (("SOXL>SOXS", 40, "24h", "co", "close", "kst"), 2, "reg.ema20.close", "SL5TP5|C1"),
    "R2": (("SOXX>SOXS", 40, "24h", "co", "break", "free"), 5, "reg.ema5.close", "SL0TP5|C2"),
}
WINS = ("y2026", "h1", "h2", "q4", "aux2025")
VARIANTS = {
    "base": {},
    "a_no_overnight": dict(a=True),
    "b_stop_market": dict(b=True),
    "c_tp_2hs": dict(c=True),
    "d_1min_order": dict(d=True),
    "h_entry_bar": dict(h=True),
    "e_delay5": dict(delay=5),
    "e_delay10": dict(delay=10),
    "f_cost3x": dict(cm=3.0),
    "abcd": dict(a=True, b=True, c=True, d=True),
    "abcdh_cost3x": dict(a=True, b=True, c=True, d=True, h=True, cm=3.0),
    "abcdh_delay5": dict(a=True, b=True, c=True, d=True, h=True, delay=5),
    "abcdh_delay10": dict(a=True, b=True, c=True, d=True, h=True, delay=10),
    "g_stress_d5": dict(a=True, b=True, c=True, d=True, h=True, delay=5, cm=3.0),
    "g_stress": dict(a=True, b=True, c=True, d=True, h=True, delay=10, cm=3.0),
}

_ONE = {}
NEED = set()          # 1분봉이 필요한 5분봉 시작 시각(ns)
MISS = {"n": 0}


def one_min():
    if "df" not in _ONE:
        p = ONE_DIR / "SOXS.parquet"
        _ONE["df"] = pd.read_parquet(p) if p.exists() else None
    return _ONE["df"]


def order_1m(t5, stop, thr, o5):
    """5분봉(시작 t5) 안에서 손절·목표 중 먼저 닿은 쪽. 'stop'|'tp'|None(자료 없음)."""
    d = one_min()
    NEED.add(int(t5))
    if d is None:
        return None
    t0 = pd.Timestamp(int(t5), tz="UTC").tz_convert(E.ET)
    w = d[(d.index >= t0) & (d.index < t0 + pd.Timedelta(minutes=5))]
    if len(w) == 0:
        return None
    sc = o5 / w["Open"].iloc[0] if w["Open"].iloc[0] > 0 else 1.0      # 분할 기준 차이 보정(보통 1)
    if abs(sc - 1) > 0.2:
        sc = 1.0 if abs(o5 / w["Open"].iloc[0] - 1) > 0.5 else sc
    for lo, hi in zip(w["Low"].to_numpy() * sc, w["High"].to_numpy() * sc):
        s_hit, t_hit = (stop > 0 and lo <= stop), hi >= thr
        if s_hit:
            return "stop"
        if t_hit:
            return "tp"
    return None


def prep(base, k, filt, exit_name, delay):
    ev, R, XT = S.load(base)
    s = E.EXIT_NAMES.index(exit_name)
    m = (ev.k.to_numpy() == k) & AR.regime_masks(ev.t_sig.to_numpy())[filt]
    sub = ev[m].reset_index(drop=True)
    r0 = R[m, s]
    pair, size, mode, red, entry, execmode = base
    src, exe = E.PAIRS[pair]
    if delay:
        raw = sub[["k", "i_bar", "i_feat", "t_sig", "px_sig", "sd", "ph"]].copy()
        orig_t = raw["t_sig"].to_numpy().copy()
        raw["t_sig"] = orig_t + delay * E.NS_MIN
        raw["t_sig0"] = orig_t
        sub = E.attach_entry(raw, exe, execmode)
        r0 = None
    ex = E.exec_arrays(exe)
    dls = E.deadlines(src, size, mode, entry, sub, ex, execmode)
    dl = E.EXITS[s]["dl"]
    return sub, r0, ex, dls[dl], E.EXITS[s]


def simulate(sub, ex, dlt, spec, f):
    a, b, c, d, h = (f.get(x, False) for x in "abcdh")
    cm = f.get("cm", 1.0)
    scan_end, fin_j, fin_px, fin_hs, fin_t = dlt
    t_ex, o, hi, lo, hs, wall, ph = ex["t"], ex["o"], ex["h"], ex["l"], ex["hs"] * cm, ex["wall"], ex["ph"]
    n_ex = len(t_ex)
    sl, tp = spec["sl"], spec["tp"]
    ej = sub["ej"].to_numpy()
    ret = np.full(len(sub), np.nan)
    xt = np.full(len(sub), -1, np.int64)
    how = np.array(["-"] * len(sub), dtype=object)
    for e in range(len(sub)):
        se = scan_end[e]
        if se < 0 or np.isnan(fin_px[e]):
            continue
        j0 = ej[e]
        paid = o[j0] * (1 + hs[j0])
        stop = paid * (1 - sl) if sl > 0 else -1.0
        tgt = paid * (1 + tp) if tp > 0 else np.inf
        done = False
        start = j0 if h else j0 + 1
        for j in range(start, se + 1):
            if a and (ph[j] == E.OVERNIGHT or wall[j] == 240):
                continue
            thr = tgt * (1 + (2 * hs[j] if c else max(0.0002, hs[j])))
            first_bar = (j == j0)
            o_j = o[j]
            # 진입 봉: 시가 = 매수가 근처이므로 시가 갭 판정 없음
            s_hit = stop > 0 and lo[j] <= stop
            t_hit = tgt < np.inf and hi[j] >= thr
            if not first_bar and stop > 0 and o_j <= stop:
                ret[e] = o_j * (1 - hs[j]) / paid - 1; xt[e] = t_ex[j] + 5 * E.NS_MIN; how[e] = "stop_gap"; done = True; break
            if (a or d) and not first_bar and tgt < np.inf and o_j >= tgt and t_hit:   # 시가가 이미 목표 위면 시가 체결(현실판만)
                ret[e] = o_j / paid - 1; xt[e] = t_ex[j] + 5 * E.NS_MIN; how[e] = "tp_gap"; done = True; break
            first = None
            if s_hit and t_hit:
                if d and ph[j] != E.OVERNIGHT:
                    first = order_1m(t_ex[j], stop, thr, o_j)
                    if first is None:
                        MISS["n"] += 1
                        first = "stop"
                else:
                    first = "stop"
            elif s_hit:
                first = "stop"
            elif t_hit:
                first = "tp"
            if first == "stop":
                if b:
                    jn = min(j + 1, n_ex - 1)
                    if wall[jn] == 240 and jn + 1 < n_ex:
                        jn += 1
                    ret[e] = o[jn] * (1 - hs[jn]) / paid - 1; xt[e] = t_ex[jn] + 5 * E.NS_MIN; how[e] = "stop_mkt"
                else:
                    ret[e] = min(o_j, stop) * (1 - hs[j]) / paid - 1; xt[e] = t_ex[j] + 5 * E.NS_MIN; how[e] = "stop"
                done = True
                break
            if first == "tp":
                ret[e] = max(o_j, tgt) / paid - 1; xt[e] = t_ex[j] + 5 * E.NS_MIN; how[e] = "tp"; done = True
                break
        if not done:
            fh = fin_hs[e] * cm
            ret[e] = fin_px[e] * (1 - fh) / paid - 1
            xt[e] = fin_t[e]
            how[e] = "deadline"
    return ret, xt, how


def report(sub, ret, xt):
    rep, take = E.strategy_report(sub, ret, xt, windows=WINS)
    return rep, take


def run(name, f):
    base, k, filt, ex_name = CANDS[name]
    sub, r0, ex, dlt, spec = prep(base, k, filt, ex_name, f.get("delay", 0))
    ret, xt, how = simulate(sub, ex, dlt, spec, f)
    rep, take = report(sub, ret, xt)
    return sub, ret, xt, how, rep, take, r0


def main():
    rows, phase_rows, trade_rows, out = [], [], [], {}
    for name in CANDS:
        out[name] = {}
        for vn, f in VARIANTS.items():
            sub, ret, xt, how, rep, take, r0 = run(name, f)
            if vn == "base" and r0 is not None:
                diff = np.nanmax(np.abs(ret - r0))
                out[name]["engine_repro_maxdiff"] = float(diff)
                print(name, "엔진 재현 최대 차", diff, flush=True)
            row = {"cand": name, "variant": vn}
            for w in WINS:
                row[f"{w}_n"] = int(rep[w]["n"])
                row[f"{w}_cum"] = round(rep[w]["compound"] * 100, 1) if rep[w]["n"] else np.nan
                row[f"{w}_mean"] = round(rep[w]["mean"] * 100, 2) if rep[w]["n"] else np.nan
            m26 = take & E.window_mask(sub["sd_entry"].to_numpy(), "y2026")
            hc = pd.Series(how[m26]).value_counts().to_dict()
            row["exit_mix_2026"] = json.dumps(hc, ensure_ascii=False)
            mon = rep["monthly"]
            row["months_pos"] = f"{sum(v > 0 for v in mon.values())}/{len(mon)}"
            rows.append(row)
            out[name][vn] = row
            print(name, vn, {w: (row[f"{w}_n"], row[f"{w}_cum"]) for w in WINS}, hc, flush=True)
            if vn in ("base", "g_stress"):
                phe = sub["ph_entry"].to_numpy()
                for p in range(4):
                    mm = m26 & (phe == p)
                    phase_rows.append({"cand": name, "variant": vn, "phase": E.PHASES[p], "n": int(mm.sum()),
                                       "share": round(mm.sum() / max(m26.sum(), 1) * 100, 1),
                                       "mean": round(np.nanmean(ret[mm]) * 100, 2) if mm.any() else np.nan,
                                       "cum": round((np.prod(1 + ret[mm]) - 1) * 100, 1) if mm.any() else np.nan,
                                       "win": round((ret[mm] > 0).mean() * 100, 1) if mm.any() else np.nan})
                tt = sub[take].assign(ret=ret[take], t_exit=xt[take], how=how[take], variant=vn, cand=name)
                tt["entry_et"] = pd.to_datetime(tt["t_entry"], utc=True).dt.tz_convert(E.ET).astype(str)
                tt["exit_et"] = pd.to_datetime(tt["t_exit"], utc=True).dt.tz_convert(E.ET).astype(str)
                trade_rows.append(tt[["cand", "variant", "entry_et", "exit_et", "ph_entry", "how", "ret"]])
    out["need_1m_bars"] = len(NEED)
    out["missing_1m_fallback_stop_first"] = MISS["n"]
    out["one_min_available"] = one_min() is not None
    pd.DataFrame(rows).to_csv(OUT / "verify2_bracket.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(phase_rows).to_csv(OUT / "verify2_bracket_phase.csv", index=False, encoding="utf-8-sig")
    pd.concat(trade_rows).to_csv(OUT / "verify2_bracket_trades.csv", index=False, encoding="utf-8-sig")
    json.dump(out, open(OUT / "verify2_bracket.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1,
              default=lambda v: float(v) if isinstance(v, (np.floating, np.integer)) else str(v))
    # 1분봉이 필요한 날 목록(받기 단계에서 씀)
    days = sorted({pd.Timestamp(t, tz="UTC").tz_convert(E.ET).strftime("%Y-%m-%d") for t in NEED})
    (E.CACHE / "verify2_need_days.json").write_text(json.dumps(days), encoding="utf-8")
    print("1분봉 필요 봉", len(NEED), "날", len(days), "자료 없어 손절 먼저", MISS["n"])


def fetch():
    """필요한 날만 SOXS SIP 1분봉 받기(키는 fetch_alpaca.keys() 가 .env 에서 읽음, 출력·저장 안 함)."""
    import tempfile
    sys.path.insert(0, str(E.ROOT.parent / "alpaca_sip"))
    import fetch_alpaca as FA
    days = json.loads((E.CACHE / "verify2_need_days.json").read_text(encoding="utf-8"))
    head, pace = FA.keys(), FA.Pace()
    parts = []
    with tempfile.TemporaryDirectory() as td:
        for dday in days:
            st = pd.Timestamp(dday, tz=E.ET).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
            en = (pd.Timestamp(dday, tz=E.ET) + pd.Timedelta(days=1)).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
            _, n = FA.one("SOXS", st, en, head, pace, td)
            if n:
                parts.append(pd.read_parquet(os.path.join(td, "SOXS.parquet")))
            print(dday, n, flush=True)
    ONE_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.concat(parts).sort_index()
    df = df[~df.index.duplicated()]
    df.to_parquet(ONE_DIR / "SOXS.parquet")
    print("저장", len(df))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "fetch":
        fetch()
    else:
        main()
