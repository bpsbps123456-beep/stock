"""적대적 숫자·주장 점검: report.md의 숫자를 results/·verify/ 파일과 대조 (검증 전용, report·code·results 손대지 않음).

py data/derived/analysis/soxs_drawdown_odds_20261211/verify/critic_numbers.py   → verify/critic_numbers.json

- 반올림은 정확값에서 한 번(반올림 half-up)으로 잰다. 보고서 값이 다르면 '한 자리 먼저 반올림한 뒤 다시 반올림(이중 반올림)'으로
  설명되는지도 적는다.
- verify/*.json 중 수정 전(09:15~09:24) 산출물은 CONT·HALF·RACE3 대조값이 낡았을 수 있어 그 칸은 'stale' 표시한다.
- 끝에서 study.load()로 자료를 한 번 읽어 (1) 손 대응(한국 24:00 전) −7%와 장 초반 −7%의 날 겹침,
  (2) BRIEF §3 닿음 선을 글자 그대로(H_i 포함) 했을 때 J6 부호가 바뀌는지 잰다.
"""
from __future__ import annotations

import json
import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RES = ROOT / "results"
sys.path.insert(0, str(ROOT / "code"))

S = pd.read_csv(RES / "summary.csv")
M = json.loads((RES / "main.json").read_text(encoding="utf-8"))
J = json.loads((RES / "judgement.json").read_text(encoding="utf-8"))
W = json.loads((RES / "rw_null.json").read_text(encoding="utf-8"))["res"]
P = json.loads((RES / "posthoc.json").read_text(encoding="utf-8"))
A = json.loads((HERE / "audit.json").read_text(encoding="utf-8"))
B200 = json.loads((HERE / "bias_200.json").read_text(encoding="utf-8"))
B40 = json.loads((HERE / "bias.json").read_text(encoding="utf-8"))
PC = json.loads((HERE / "posthoc_critic.json").read_text(encoding="utf-8"))
RI = json.loads((HERE / "reimpl.json").read_text(encoding="utf-8"))
E = pd.read_csv(RES / "events_primary.csv", parse_dates=["date"])

checks = []


def r1(x, nd):
    q = Decimal(1).scaleb(-nd) if nd > 0 else Decimal(1)
    return float(Decimal(repr(float(x))).quantize(q, rounding=ROUND_HALF_UP))


def dbl(x, nd):
    """한 자리 더 먼저 반올림한 뒤 nd 자리로(이중 반올림)."""
    return r1(r1(x, nd + 1), nd)


def add(section, claim, report, source, computed, nd=None, note=""):
    if nd is not None and report is not None and computed is not None and not (isinstance(computed, float) and np.isnan(computed)):
        single = r1(computed, nd)
        ok = abs(single - report) < 1e-9
        status = "ok" if ok else ("rounding(double)" if abs(dbl(computed, nd) - report) < 1e-9 else "mismatch")
        checks.append(dict(section=section, claim=claim, report=report, source=source, exact=computed,
                           rounded=single, status=status, note=note))
    else:
        checks.append(dict(section=section, claim=claim, report=report, source=source, exact=computed,
                           status="note" if not note.startswith("FAIL") else "mismatch", note=note))


def g(tag, per, out, col):
    x = S[(S.tag == tag) & (S.period == per) & (S.outcome == out)]
    return float(x[col].iloc[0]) if len(x) else np.nan


DS = ["2", "3", "4", "5", "6", "7", "8", "10", "12", "15"]

# ───────────── §1 본표 ─────────────
T1 = {  # D: n, CONT, UP3, DN3, RACE3 (사건/평소 %), RC (사건/평소 %), Q4 RC (사건/평소, 날)
    "3": (224, (56, 53), (50, 51), (49, 50), (51, 52), (-0.2, 0.1), (0.0, 1.1, 44)),
    "5": (168, (56, 54), (48, 48), (48, 46), (49, 53), (0.1, 0.1), (0.9, 1.2, 37)),
    "7": (104, (59, 51), (49, 45), (50, 42), (54, 54), (-0.5, 0.3), (0.4, 1.2, 28)),
    "10": (50, (54, 49), (48, 43), (50, 38), (55, 55), (0.0, 0.3), (-0.3, 1.2, 14)),
    "12": (29, (41, 48), (48, 41), (41, 34), (56, 59), (0.2, 0.5), (-0.1, 1.1, 9)),
    "15": (11, (55, 49), (55, 44), (55, 40), (45, 49), (-0.1, 0.4), (None, None, 4)),
}
for d, (n, ct, up, dn, rc3, rc, q4) in T1.items():
    tag = f"P|HIGH_{d}"
    add("§1 table", f"-{d}% 2026 날", n, "summary.csv RC n", g(tag, "2026", "RC", "n"), 0)
    for lab, key, vals in (("CONT", "CONT", ct), ("UP3", "UP3", up), ("DN3", "DN3", dn), ("RACE3", "RACE3", rc3)):
        add("§1 table", f"-{d}% {lab} 사건", vals[0], f"summary {tag} 2026 {key} event×100", g(tag, "2026", key, "event") * 100, 0)
        add("§1 table", f"-{d}% {lab} 평소(짝지은 대조)", vals[1], f"summary {tag} 2026 {key} null×100", g(tag, "2026", key, "null") * 100, 0)
    add("§1 table", f"-{d}% RC 사건", rc[0], f"summary {tag} 2026 RC event×100", g(tag, "2026", "RC", "event") * 100, 1)
    add("§1 table", f"-{d}% RC 평소", rc[1], f"summary {tag} 2026 RC null×100", g(tag, "2026", "RC", "null") * 100, 1)
    if q4[0] is not None:
        add("§1 table", f"-{d}% Q4 RC 사건", q4[0], f"summary {tag} Q4 RC event×100", g(tag, "Q4", "RC", "event") * 100, 1)
        add("§1 table", f"-{d}% Q4 RC 평소", q4[1], f"summary {tag} Q4 RC null×100", g(tag, "Q4", "RC", "null") * 100, 1)
    add("§1 table", f"-{d}% Q4 날", q4[2], f"summary {tag} Q4 RC n", g(tag, "Q4", "RC", "n"), 0)
# 별표(p<0.05) 칸
stars = []
for d in T1:
    for key in ("CONT", "UP3", "DN3", "RACE3", "RC"):
        p = g(f"P|HIGH_{d}", "2026", key, "p")
        if p < 0.05:
            stars.append(f"-{d}% {key} p={p:.3f}")
add("§1 table", "별표(*)는 −10% DN3 한 칸", None, "summary P|HIGH_D 2026 p<0.05 (표에 나온 6행)", stars,
    note="ok" if stars == ["-10% DN3 p=0.049"] else "FAIL")

# 머리말 bullet
race = {d: g(f"P|HIGH_{d}", "2026", "RACE3", "event") * 100 for d in DS}
add("headline", "'+3% 먼저'는 반반(46~55%)", "46~55", "summary RACE3 event 10 D",
    {d: round(v, 2) for d, v in race.items()},
    note=f"FAIL: 범위 {min(race.values()):.2f}~{max(race.values()):.2f}% → 45~56% (본표 −15% 45, −12% 56과 머리말이 어긋남)")
dn_ev = {d: round(g(f"P|HIGH_{d}", "2026", "DN3", "event") * 100, 1) for d in DS if float(d) >= 6}
dn_nu = {d: round(g(f"P|HIGH_{d}", "2026", "DN3", "null") * 100, 1) for d in DS if float(d) >= 6}
add("headline", "−6% 이상 −3% 더 빠짐 50% 안팎, 평소 38~42%", "50 / 38~42", "summary DN3 event/null D≥6",
    dict(event=dn_ev, null=dn_nu), note="FAIL: −12%는 41.4% 대 33.8%(범위 밖), −15%는 54.5% 대 39.5%")
rc_eff = {d: round(M["judge"][d]["rc_eff"] * 100, 2) for d in DS}
add("headline", "종가까지 평균은 평소보다 0~0.75%p 낮음", "0~0.75", "main.json judge rc_eff", rc_eff,
    note="ok: 10개 모두 음수, −0.01~−0.75")

# §1 bullet
race_eff = {d: round(g(f"P|HIGH_{d}", "2026", "RACE3", "effect") * 100, 2) for d in DS}
add("§1 bullet", "'+3%가 먼저'는 모든 낙폭에서 평소와 4%p 안", "≤4", "summary RACE3 effect", race_eff,
    note="borderline: −5%가 −4.09%p. 10개 중 9개가 음수(−7%만 +0.80) — 방향은 일관되게 '+3% 먼저'가 덜 옴(서로 겹친 사건이라 독립 아님)")
for d, (ev, nu) in {"7": (38, 36), "10": (18, 20)}.items():
    add("§1 bullet", f"절반 회복 −{d}% 사건", ev, f"summary P|HIGH_{d} 2026 HALF event×100", g(f"P|HIGH_{d}", "2026", "HALF", "event") * 100, 0)
    add("§1 bullet", f"절반 회복 −{d}% 평소", nu, f"summary P|HIGH_{d} 2026 HALF null×100", g(f"P|HIGH_{d}", "2026", "HALF", "null") * 100, 0)
# 변동 감안 HALF 결손(3~6%p): bias 모형 b 평균을 지금 HALF 효과에서 뺀 값
half_now = {d: g(f"P|HIGH_{d}", "2026", "HALF", "effect") for d in DS}
half_res200 = {d: round((half_now[d] - B200["models"]["b"][d]["HALF"]["eff"]["mean"]) * 100, 2) for d in DS if float(d) >= 6}
half_res40 = {d: round((half_now[d] - B40["models"]["b"][d]["HALF"]["eff"]["mean"]) * 100, 2) for d in DS if float(d) >= 6}
stale_half = {d: dict(bias_real=round(B200["real"][d]["HALF"]["ev"] * 100, 2), now=round(g(f"P|HIGH_{d}", "2026", "HALF", "event") * 100, 2))
              for d in DS if abs(B200["real"][d]["HALF"]["ev"] - g(f"P|HIGH_{d}", "2026", "HALF", "event")) > 1e-6}
add("§1 bullet", "변동 감안 가짜 자료 대비 절반 회복 3~6%p 덜", "3~6", "현재 HALF 효과 − bias 모형 b 평균(200회/40회)",
    dict(resid_b200=half_res200, resid_b40=half_res40, stale_bias_real_HALF=stale_half),
    note="FAIL(부분): −6·−10·−12·−15%만 −3.6~−5.1%p(200회), −7%는 −0.4, −8%는 +0.6. bias*.json의 'real' HALF는 수정 전 값(−3·−7%)")
dn_eff = {d: round(g(f"P|HIGH_{d}", "2026", "DN3", "effect") * 100, 2) for d in DS if float(d) >= 6}
add("§1 bullet", "−6% 이상 '−3% 더 빠짐' 평소보다 8~12%p 높음", "8~12", "summary DN3 effect D≥6", dn_eff,
    note="FAIL(부분): −12% +7.6, −15% +15.1 — '−6% 이상' 전체 범위는 7.6~15.1%p")
share = {d: round(B200["models"]["b"][d]["DN3"]["vs_real"]["share_explained"], 2) for d in DS if float(d) >= 6}
rvm = {d: round(B200["real_rv_matched"][d]["DN3"]["eff_rv_matched"] / B200["real_rv_matched"][d]["DN3"]["eff_unscaled_selfcheck"], 2)
       for d in ("6", "7", "10")}
add("§1 bullet", "그날 변동 탓 몫 15~30%뿐", "15~30%", "bias_200 models.b DN3 vs_real.share_explained; real_rv_matched",
    dict(model_b_share=share, rv_matched_remaining_share=rvm),
    note="FAIL(부분): −6~−10%는 0.15~0.29 맞음, −12% 0.74·−15% 0.51. 사후 실현변동 맞춤(rv_matched)으로는 −6/−7/−10%에서 DN3 효과의 55~72%만 남음(28~45% 설명)")
up_eff = {d: round(g(f"P|HIGH_{d}", "2026", "UP3", "effect") * 100, 2) for d in DS}
add("§1 bullet", "−7%·−10%에서 +3% 반등도 4~5%p 함께 오름", "4~5", "summary UP3 effect", {k: up_eff[k] for k in ("7", "10")},
    note="ok(3.78·5.11). 다만 −12% +6.90, −15% +11.05도 함께 오름")
asym = {d: dict(DN3=round(g(f"P|HIGH_{d}", "2026", "DN3", "effect") * 100, 2), UP3=up_eff[d],
                ASYM=round(B200["models"]["b"][d]["ASYM"]["real"] * 100, 2), z=round(B200["models"]["b"][d]["ASYM"]["z"], 2))
        for d in DS if float(d) >= 5}
add("§1 bullet", "아래쪽만 늘어난 것은 −6% 하나, z 1.6", "−6%만; z 1.6", "summary DN3/UP3 effect; bias_200 models.b ASYM", asym,
    note="FAIL: −8%도 DN3 +8.42·UP3 −2.26로 아래쪽만 늘었고 비대칭(+5.34)이 −6%(+4.73)보다 큼(z 1.24). D≥5 전부 ASYM>0, 어느 것도 z<2")
for d in ("6",):
    add("§1 bullet", "−6% DN3 50.7 대 42.4, UP3 44.8 대 45.9", "50.7/42.4/44.8/45.9", "summary P|HIGH_6",
        [round(g("P|HIGH_6", "2026", k, c) * 100, 2) for k in ("DN3",) for c in ("event", "null")] +
        [round(g("P|HIGH_6", "2026", "UP3", c) * 100, 2) for c in ("event", "null")], note="ok")
cont_eff = {d: round(g(f"P|HIGH_{d}", "2026", "CONT", "effect") * 100, 2) for d in DS}
add("§1 bullet", "종가가 더 낮을 확률 −3~−10%에서 2~7%p 높음, −12% 반대", "2~7", "summary CONT effect", cont_eff,
    note="ok(1.84~7.32; −12% −6.35). −15%도 +5.27")
cont_p = {d: round(g(f"P|HIGH_{d}", "2026", "CONT", "p"), 3) for d in DS}
rc_p = {d: round(M["judge"][d]["p"], 4) for d in DS}
add("§1 bullet", "낙폭 10개 중 보정 전 p 최저는 −7%의 0.13", 0.13, "CONT 문맥인데 0.13은 RC p", dict(CONT_p=cont_p, RC_p=rc_p),
    note="FAIL(라벨): CONT p 최저 0.141(−7%), RC p 최저 0.130(−7%). 문장이 CONT 단락 안이라 어느 p인지 흐림")
x25 = E[(E.D == 0.10) & (E.date.dt.year == 2025)]
add("§1 bullet", "2025 −10% 사건 17일, 2025-04-09 종가까지 −50%", "17; −50%", "events_primary.csv D=0.10 2025",
    dict(n=int(len(x25)), rc_0409=float(x25[x25.date == "2025-04-09"].RC.iloc[0]), mean=float(x25.RC.mean()),
         mean_ex0409=float(x25[x25.date != "2025-04-09"].RC.mean())), note="ok")

# ───────────── §2 판정표 ─────────────
T2 = {  # eff, lo, hi, holm, h1, h2, q4, gates J1..J6
    "2": (-0.05, -0.8, 0.7, 1.00, 0.11, -0.22, -0.47, "✗✗✓✓✗✗"),
    "3": (-0.26, -1.1, 0.5, 1.00, 0.05, -0.61, -1.17, "✗✗✓✗✗✓"),
    "4": (-0.04, -0.9, 0.8, 1.00, 0.15, -0.26, -0.50, "✗✗✓✗✗✗"),
    "5": (-0.01, -1.0, 0.9, 1.00, -0.02, -0.01, -0.35, "✗✓✓✓✗✗"),
    "6": (-0.52, -1.4, 0.4, 1.00, -0.63, -0.40, -0.68, "✗✓✓✗✗✓"),
    "7": (-0.75, -1.8, 0.2, 1.00, -0.91, -0.59, -0.80, "✗✓✓✗✓✓"),
    "8": (-0.53, -1.5, 0.6, 1.00, -0.34, -0.73, -1.01, "✗✓✓✗✗✓"),
    "10": (-0.30, -1.7, 1.0, 1.00, 0.19, -0.83, -1.49, "✗✗✓✗✗✗"),
    "12": (-0.36, -1.7, 1.1, 1.00, -1.39, 0.47, -1.19, "✗✗✓✗✗✗"),
    "15": (-0.46, -2.4, 2.0, 1.00, -1.44, 0.35, -0.71, "✗✗✓✓✗✗"),
}
for d, (eff, lo, hi, holm, h1, h2, q4, gates) in T2.items():
    v = M["judge"][d]
    add("§2 table", f"{d}% 효과", eff, "main.json judge rc_eff×100", v["rc_eff"] * 100, 2)
    add("§2 table", f"{d}% 95% 아래", lo, "main.json judge lo×100", v["lo"] * 100, 1)
    add("§2 table", f"{d}% 95% 위", hi, "main.json judge hi×100", v["hi"] * 100, 1)
    add("§2 table", f"{d}% Holm p", holm, "main.json judge p_holm", v["p_holm"], 2)
    add("§2 table", f"{d}% 상반기", h1, "main.json judge h1×100", v["h1"] * 100, 2)
    add("§2 table", f"{d}% 하반기", h2, "main.json judge h2×100", v["h2"] * 100, 2)
    add("§2 table", f"{d}% 최근 분기", q4, "main.json judge q4×100", v["q4"] * 100, 2)
    gj = J["down"]["per_D"][d]["gates"]
    calc = "".join("✓" if gj[k] else "✗" for k in ("J1", "J2", "J3", "J4", "J5", "J6"))
    add("§2 table", f"{d}% 관문 J1~J6", gates, "judgement.json down.per_D", calc, note="ok" if calc == gates else "FAIL")
add("§2 bullet", "문턱 없음(하락·거울 모두)", "null/null", "judgement.json threshold",
    [J["down"]["threshold"], J["up"]["threshold"]], note="ok" if J["down"]["threshold"] is None and J["up"]["threshold"] is None else "FAIL")
j4 = {d: round((M["judge"][d]["race3"] - M["judge"][d]["race3_null"]) * 100, 2) for d in ("2", "5", "15")}
add("§2 bullet", "J4는 2·5·15%만, 차이 1~4%p", "1~4", "main.json race3 − race3_null", j4, note="ok(5%는 4.09)")
rwm = {d: round(W[d]["RC"]["mean"] * 100, 3) for d in DS}
add("§2 bullet", "J5 |평균| ≤ 0.09%p", 0.09, "rw_null.json RC mean×100", rwm, note="ok(최대 |−0.091| at 15%, 반올림)")
add("§2 bullet", "J5 실제 효과 5백분위 아래는 −7%(4백분위)뿐", 0.035, "rw_null.json RC pct_real",
    {d: W[d]["RC"]["pct_real"] for d in DS}, note="ok(−7% 0.035; 다음은 −6% 0.065)")

# ───────────── §3 먼저 오른 날 ─────────────
T3 = [("S|HIGH_5|U3|any", 86, (45, 54), (51, 53), (1.2, 0.2)),
      ("S|HIGH_5|U3|first60", 60, (40, 53), (54, 53), (1.6, 0.3)),
      ("S|HIGH_7|U3|any", 49, (57, 51), (51, 55), (0.3, 0.4)),
      ("S|HIGH_10|U3|any", 20, (55, 49), (50, 51), (0.6, 0.3)),
      ("S|HIGH_7|U5|any", 37, (51, 48), (61, 56), (0.5, 0.6))]
for tag, n, ct, rc3, rc in T3:
    add("§3 table", f"{tag} 날", n, f"summary {tag} 2026 RC n", g(tag, "2026", "RC", "n"), 0)
    add("§3 table", f"{tag} CONT 사건", ct[0], "summary event×100", g(tag, "2026", "CONT", "event") * 100, 0)
    add("§3 table", f"{tag} CONT 평소", ct[1], "summary null×100", g(tag, "2026", "CONT", "null") * 100, 0)
    add("§3 table", f"{tag} RACE3 사건", rc3[0], "summary event×100", g(tag, "2026", "RACE3", "event") * 100, 0)
    add("§3 table", f"{tag} RACE3 평소", rc3[1], "summary null×100", g(tag, "2026", "RACE3", "null") * 100, 0)
    add("§3 table", f"{tag} RC 사건", rc[0], "summary event×100", g(tag, "2026", "RC", "event") * 100, 1)
    add("§3 table", f"{tag} RC 평소", rc[1], "summary null×100", g(tag, "2026", "RC", "null") * 100, 1)
add("§3 table", "별표: U3 first60 CONT p<0.05", 0.05, "summary p", g("S|HIGH_5|U3|first60", "2026", "CONT", "p"), note="ok(0.039)")
add("§3 text", "최근 분기 15일, 종가 더 낮음 27% 대 44%", "15; 27/44", "summary S|HIGH_5|U3|first60 Q4 CONT",
    [g("S|HIGH_5|U3|first60", "Q4", "CONT", "n"), round(g("S|HIGH_5|U3|first60", "Q4", "CONT", "event") * 100, 2),
     round(g("S|HIGH_5|U3|first60", "Q4", "CONT", "null") * 100, 2)], note="ok(첫 1시간 고점 행의 Q4다; 문장은 어느 행인지 안 밝힘)")

# ───────────── §4 사후 단서 ─────────────
eh = P["early_high"]["7"]
add("§4 table", "① 2026 효과", -2.77, "posthoc.json early_high.7.2026.RC.eff×100", eh["2026"]["RC"]["eff"] * 100, 2)
add("§4 table", "① 2026 아래", -4.4, "lo×100", eh["2026"]["RC"]["lo"] * 100, 1)
add("§4 table", "① 2026 위", -1.0, "hi×100", eh["2026"]["RC"]["hi"] * 100, 1)
add("§4 table", "① 2026 날", 37, "n", eh["2026"]["RC"]["n"], 0)
add("§4 table", "① 종가 더 낮음 사건", 73, "CONT event×100", eh["2026"]["CONT"]["event"] * 100, 0)
add("§4 table", "① 종가 더 낮음 평소", 50, "CONT null×100", eh["2026"]["CONT"]["null"] * 100, 0)
for per, val, n in (("H1", -1.28, 16), ("H2", -3.90, 21), ("Q4", -4.21, 13), ("2025", -4.72, 10)):
    add("§4 table", f"① {per}", val, f"posthoc early_high.7.{per}.RC.eff×100", eh[per]["RC"]["eff"] * 100, 2)
    add("§4 table", f"① {per} 날", n, "n", eh[per]["RC"]["n"], 0)
op = P["open"]["5"]
add("§4 table", "② 2026 효과", -1.07, "posthoc open.5.2026.RC.eff×100", op["2026"]["RC"]["eff"] * 100, 2)
add("§4 table", "② 2026 아래", -2.0, "lo×100", op["2026"]["RC"]["lo"] * 100, 1)
add("§4 table", "② 2026 위", -0.1, "hi×100", op["2026"]["RC"]["hi"] * 100, 1)
add("§4 table", "② 2026 날", 81, "n", op["2026"]["RC"]["n"], 0)
for per, val in (("H1", -0.37), ("H2", -1.98), ("Q4", -2.54), ("2025", -0.89)):
    add("§4 table", f"② {per}", val, f"posthoc open.5.{per}.RC.eff×100", op[per]["RC"]["eff"] * 100, 2)
fo = PC["familywise"]["observed"]
nl = PC["familywise"]["nulls"]
add("§4 rebuttal", "볼 수 있었던 칸 44~231개, t −3.0", "44/231; −3.0", "posthoc_critic familywise.observed",
    [fo["eligible_narrow"], fo["eligible_wide"], round(fo["t_D7early"], 2)], note="ok")
fw = dict(signflip_maxT=[nl["signflip"]["max_abs_t_narrow"]["p_fwer_D7early"], nl["signflip"]["max_abs_t_wide"]["p_fwer_D7early"]],
          placebo_maxT=[nl["placebo"]["max_abs_t_narrow"]["p_fwer_D7early"], nl["placebo"]["max_abs_t_wide"]["p_fwer_D7early"]],
          signflip_minp=[nl["signflip"]["min_p"]["narrow"]["p_fwer_minp_D7early"], nl["signflip"]["min_p"]["wide"]["p_fwer_minp_D7early"]],
          placebo_minp=[nl["placebo"]["min_p"]["narrow"]["p_fwer_minp_D7early"], nl["placebo"]["min_p"]["wide"]["p_fwer_minp_D7early"]],
          strict=[nl[k]["min_p"]["narrow_strict"][m] for k in ("signflip", "placebo") for m in ("p_fwer_maxt_D7early", "p_fwer_minp_D7early")])
add("§4 rebuttal", "잡음에서 가장 센 칸이 이만큼 나올 확률 15~40%, 좁은 묶음 4~15%", "15~40; 4~15", "posthoc_critic familywise.nulls", fw,
    note="ok for max-t(0.154~0.396), strict 0.041~0.145. min-p 방식은 0.071~0.533으로 넓음 — 같은 반박의 다른 통계는 생략")
ov = PC["concentration"]["day_overlap_2026"]
add("§4 rebuttal", "−6%·−8% 장 초반 칸은 ①과 같은 날(37/37, 26/26)", "37/37; 26/26", "posthoc_critic concentration.day_overlap_2026 / nested",
    dict(ov, D6early_not_D7early=PC["concentration"]["nested_decomposition_2026"]["D6early_not_D7early"]),
    note="FAIL(라벨): −6% 장 초반은 56일(①의 37일 전부 + 19일), 그 19일 효과 +2.84%p(p 0.009). −8% 26일은 모두 ① 안")
rob = {k: {kk: round(vv["p"], 4) for kk, vv in PC["robustness"][k].items()} for k in ("6", "7", "8")}
add("§4 rebuttal", "2·5분 지연, 닿음, 변동 맞춤에서 유의성을 잃는다", "lose", "posthoc_critic robustness p", rob,
    note="FAIL(모호·부분 오류): ① 자체는 2분 p 0.0024, 5분 0.0004, 변동 맞춤 0.0004로 유지(닿음만 0.13). 이웃 −8%는 5분 지연 p 0.046으로 유지")
d25 = PC["extras"]["D7early_2025"]
add("§4 rebuttal", "2025 재현은 04-09(−52%p) 하루, 빼면 +0.58%p", "−52; +0.58", "posthoc_critic extras.D7early_2025",
    dict(eff_0409=[x["eff"] for x in d25["days"] if x["date"] == "2025-04-09"][0], eff_0408=[x["eff"] for x in d25["days"] if x["date"] == "2025-04-08"][0],
         ex0409=d25["ex_2025-04-09"], ex0407to09=d25["ex_2025-04-07to09"]),
    note="숫자 ok. 다만 4/8이 +34%p라 4/9만 뺀 값이 +0.58로 뒤집힘. 관세 급변 4/7~4/9를 함께 빼면 −2.29%p(t −2.5, 7일, 중앙값 −2.6, 음수 86%) — 반박이 한쪽만 보임")
cc = PC["concentration"]["7"]
add("§4 rebuttal", "상위 5일 59%, 빼면 −1.30 [−2.9, +0.6]", "59%; −1.30 [−2.9,+0.6]", "posthoc_critic concentration.7",
    dict(top5=[(x["date"], round(x["eff"] * 100, 1)) for x in cc["top5_neg_days"]], share=cc["top5_share_of_sum"],
         without=cc["mean_without_top5_neg"], ci=cc["ci_without_top5_neg"], sym_trim=cc["mean_without_top5_abs"],
         sym_ci=cc["ci_without_top5_abs"], median=cc["median"], wilcoxon=cc["wilcoxon_p"], sign=cc["sign_test_p"], lowo_p_max=cc["lowo_p_max"]),
    note="숫자 ok. 다만 음수 꼬리만 자른 비대칭 절단. 양쪽 |효과| 상위 5일을 빼면 −1.95 [−3.2, −0.5]로 유지, 중앙값 −3.5, Wilcoxon p 0.003, 부호 p 0.008, 주 하나 빼기 최대 p 0.009 — 칸 안에서는 견고")
oo = PC["open_overlap"]["OPEN_5"]
add("§4 rebuttal", "② 날 중 32일이 ①과 같음, ① 날 빼면 +0.28%p", "32; +0.28", "posthoc_critic open_overlap.OPEN_5",
    [oo["open_days_in_high7early"], round(oo["open_events_not_high7early_days"]["mean"] * 100, 2)], note="ok")
mm = PC["extras"]["D7early_matched_no_lookahead"]
add("§4 rebuttal", "시가 대비 수익 짝지어도 −1.83%p(p 0.067)", "−1.83; 0.067", "posthoc_critic extras.D7early_matched_no_lookahead",
    {k: (round(v["diff"] * 100, 2), round(v["p"], 4)) for k, v in mm.items()} | dict(momentum_resid=(round(PC["extras"]["D7early_momentum_prediction_no_lookahead"]["residual"] * 100, 2), PC["extras"]["D7early_momentum_prediction_no_lookahead"]["p"])),
    note="숫자 ok. 세 짝짓기 중 가장 약한 것만 인용(전일 종가 기준 −3.00 p 0.004, 시가+갭 −2.17 p 0.038, 회귀 잔차 −2.86 p 0.001)")
add("§4 text", "한국 24:00 전 −7%: −1.3% 대 +0.8%, 39일, p 0.011", "−1.3/+0.8; 39; 0.011", "summary P|HIGH_7|manual 2026 RC",
    [round(g("P|HIGH_7|manual", "2026", "RC", c) * 100, 3) for c in ("event", "null")] + [g("P|HIGH_7|manual", "2026", "RC", "n"), g("P|HIGH_7|manual", "2026", "RC", "p")], note="ok")
add("§4 text", "한국 24:00 전 −7% −3% 더 빠짐 사건", 80, "summary P|HIGH_7|manual 2026 DN3 event×100", g("P|HIGH_7|manual", "2026", "DN3", "event") * 100, 0)
add("§4 text", "한국 24:00 전 −7% −3% 더 빠짐 평소", 55, "summary P|HIGH_7|manual 2026 DN3 null×100", g("P|HIGH_7|manual", "2026", "DN3", "null") * 100, 0)
fp = PC["extras"]["forward_record_power"]
add("§4 text", "확인에 약 36건(11개월), −1%p면 275건(7년)", "36/11개월; 275/7년", "posthoc_critic extras.forward_record_power",
    dict(n36=fp["n_needed_if_true_eff_2_77"], months=fp["n_needed_if_true_eff_2_77"] / fp["events_per_month_2026"],
         n275=fp["n_needed_if_true_eff_1_0"], years=fp["n_needed_if_true_eff_1_0"] / fp["events_per_month_2026"] / 12), note="ok")

# ───────────── §5 매매 번역 ─────────────
of = M["overfit"]
add("§5", "PBO 34%", 34, "main.json overfit.pbo.pbo×100", of["pbo"]["pbo"] * 100, 0)
add("§5", "표본 밖 백분위 중앙 73%", 73, "overfit.pbo.median_oos_percentile×100", of["pbo"]["median_oos_percentile"] * 100, 0)
add("§5", "조합 70", 70, "overfit.pbo.splits", of["pbo"]["splits"], 0)
add("§5", "유효 시행 347", 347, "overfit.eff", of["eff"], 0)
add("§5", "설정 1,808", 1808, "info.grid_live", M["info"]["grid_live"], 0)
add("§5", "DSR 0.39", 0.39, "overfit.dsr.dsr", of["dsr"]["dsr"], 2)
pv = A["5_grid"]["pbo_variants"]
add("§5", "모두 넣거나 1건 이상: PBO 34%, DSR 0.34~0.39", "34; 0.34~0.39", "audit.json 5_grid.pbo_variants",
    {k: (round(v["pbo"], 3), round(v["dsr"], 3)) for k, v in pv.items()}, note="ok")
add("§5", "1위 OPEN_3|U5|first60|sell|B3, 7건 +18.7%", "7; 18.7", "main.json overfit.top20[0]",
    [of["top20"][0]["name"], of["top20"][0]["trades"], round(of["chosen_total"] * 100, 2)], note="ok")
add("§5", "이동 전방 +5.8%", 5.8, "main.json wf.total×100", M["wf"]["total"] * 100, 1)
add("§5", "이동 전방 10~12월 −4.0%", -4.0, "main.json wf.q4×100", M["wf"]["q4"] * 100, 1)
add("§5", "편도 0.1% −10.8%", -10.8, "main.json costs.0.001.wf.total×100", M["costs"]["0.001"]["wf"]["total"] * 100, 1)
add("§5", "편도 0.25% −23.0%", -23.0, "main.json costs.0.0025.wf.total×100", M["costs"]["0.0025"]["wf"]["total"] * 100, 1)
add("§5", "본 묶음 규칙 4~12월 −15.4%", -15.4, "main.json wf_primary.total×100", M["wf_primary"]["total"] * 100, 1)
add("§5", "본 묶음 규칙 10~12월 −30.1%", -30.1, "main.json wf_primary.q4×100", M["wf_primary"]["q4"] * 100, 1)
nov = [m for m in M["wf_primary"]["months"] if m["month"] == 202611][0]
add("§5", "11월 17건 −27.1%", -27.1, "main.json wf_primary.months[202611].ret×100", nov["ret"] * 100, 1, note=f"trades={nov['trades']}")
ms = M["midnight_stop"]
d26 = {d: (round(ms[d]["2026"]["diff_mean_hit"] * 100, 2), round(ms[d]["2026"]["p"], 4)) for d in DS}
add("§5", "자정 손절 2026 −0.7~+0.3%p, 모두 p ≥ 0.22", "−0.7~+0.3; p≥0.22", "main.json midnight_stop[D]['2026']", d26, note="ok(−0.70~+0.33, p 최소 0.2204)")
h2 = {d: (round(ms[d]["H2"]["diff_mean_hit"] * 100, 2), round(ms[d]["H2"]["p"], 3)) for d in ("2", "3", "4", "5", "6", "7")}
add("§5", "하반기 −2~−6% 손절 −1.0~−1.7%p 손해", "−1.0~−1.7", "main.json midnight_stop[D]['H2']", h2,
    note="FAIL(반올림): −2~−6%는 −1.13~−1.65 → −1.1~−1.7. −1.0은 −7%(−1.03) 값. −3·−5%는 p 0.046·0.040")
q4m = {d: (round(ms[d]["Q4"]["diff_mean_hit"] * 100, 2), ms[d]["Q4"]["hits"]) for d in DS}
add("§5", "자정 손절 최근 분기(보고서에 없음)", None, "main.json midnight_stop[D]['Q4']", q4m, note="참고: 최근 분기 −2~−7% 손절은 −0.8~−3.1%p(10~16건)")
add("§6", "자정 손절 −3%: 19일 대 112일", "19; 112", "audit 3d_midnight_stop.by_D_2026.3 / main.json",
    dict(audit_code=A["3d_midnight_stop"]["by_D_2026"]["3"]["days_code"], audit_literal=A["3d_midnight_stop"]["by_D_2026"]["3"]["days_literal"],
         main_now=ms["3"]["2026"]["days"]), note="ok(수정 뒤 112; 감사관 글자 그대로 구현은 111로 1일 차이 — 감사 json은 수정 전 산출)")
lit = {d: (A["3d_midnight_stop"]["by_D_2026"][d]["days_literal"], ms[d]["2026"]["days"]) for d in A["3d_midnight_stop"]["by_D_2026"]}
add("§6", "자정 손절 날 수: 감사관 literal vs 수정 코드", None, "audit 3d vs main.json", lit, note="참고: 1~2일 차이가 여러 D에 남음")

# ───────────── §6 검증 ─────────────
tr = A["1a_truncation"]
add("§6", "60쌍 × 설정 62개 = 3,720회, 바뀐 사건 0", "3720; 0", "audit 1a_truncation",
    dict(pairs=len(tr["pairs_random"]) + len(tr["pairs_boundary"]), settings=tr["settings"],
         violations=tr["result"]["random30"]["violations"] + tr["result"]["boundary30"]["violations"]), note="ok")
add("§6", "대조 2,139건 차이 0", "2139; 0", "audit 2_null", [A["2_null"]["events"], max(A["2_null"]["maxabs"].values())], note="ok")
add("§6", "부트스트랩 실제 크기 5.5~7.75%", "5.5~7.75", "audit 4_stats.size_signflip_400",
    {k: v["reject05"] for k, v in A["4_stats"]["size_signflip_400"].items()}, note="ok")
add("§6", "목표 갭 체결 2만 8천 건 중 38건", "28,000; 38", "audit 3b_fill_bias_grid2026",
    [A["3b_fill_bias_grid2026"]["tp_fills"], A["3b_fill_bias_grid2026"]["tp_gap_fills"]], note="ok")
add("§6", "J5 '종가가 더 낮음' −3% 가짜 평균 +0.42 > 기준 0.40, 실제 +2.86", "0.42; 0.40; 2.86", "rw_null.json 3.CONT",
    [round(W["3"]["CONT"]["mean"] * 100, 3), round(3 * W["3"]["CONT"]["sd"] / np.sqrt(200) * 100, 3), round(W["3"]["CONT"]["real"] * 100, 3)], note="ok")
mx = []
for mdl in ("a",):
    for d, c in B200["models"][mdl].items():
        for k in ("RC", "CONT", "UP3", "DN3", "RACE3", "HALF", "FULL"):
            for e in ("eff", "effV"):
                if e in c[k]:
                    mx.append((abs(c[k][e]["t"]), d, k, e))
add("§6", "가짜 자료 2종 최대 |t| 2.97", 2.97, "bias_200 models.a 최대 |t|", max(mx)[0], 2,
    note="모형 a(기계적 편향)만의 값. 변동 살린 모형 b의 접촉 확률 칸은 |t| 최대 10.2(변동 효과라 의도된 것) — '코드가 만드는 효과 없음'은 RC·모형 a 한정")
add("§6", "독립 재구현 10개 낙폭 행 단위 일치(수정 뒤 결과 기준 아님)", None, "reimpl.json compare D2~D15",
    {d: v["mismatch_after_6sig_rounding"]["RC"] for d, v in RI["variants"]["primary(exact_bar,auction_in_path)"]["compare"].items()},
    note="RC 0 불일치. reimpl.json은 수정 전 main.json과 비교한 산출(09:15) — CONT·FULL·N_CONT 불일치가 '다른 점 3개'의 근거")

# ───────────── §7·§8 ─────────────
add("§7", "482일(2026 235일), 반일장 4일", "482; 235; 4", "main.json info", [M["info"]["days"], M["info"]["days2026"], len(M["info"]["dropped"])], note="ok")
add("§7", "12월은 7일뿐이라 11월 더함", 7, "audit 2_null.months_extended_with_prev", A["2_null"]["months_extended_with_prev"], note="ok")
h1n = {d: round(g(f"P|HIGH_{d}", "H1", "RC", "null") * 100, 2) for d in DS}
h2n = {d: round(g(f"P|HIGH_{d}", "H2", "RC", "null") * 100, 2) for d in DS}
add("§8", "상반기·하반기 '평소' −0.7%와 +1.0%", "−0.7; +1.0", "summary P|HIGH_D H1/H2 RC null", dict(H1=h1n, H2=h2n), note="ok(낙폭마다 −0.2~−0.7, +0.8~+1.1)")
add("§8", "−10% 이상 2026 50일·최근 분기 14일", "50; 14", "main.json judge.10", [M["judge"]["10"]["n"], M["judge"]["10"]["q4_n"]], note="ok")

# 탐색 범위(§7): 실제로 잰 칸
tags = S.tag.unique()
desc = [t for t in tags if t.startswith("S|")]
prim = [t for t in tags if t.startswith("P|")]
add("§7", "사건 정의 1,500개, 결과 12종", "1500; 12", "summary.csv 태그·결과 종류",
    dict(summary_rows=int(len(S)), tags=int(len(tags)), desc_configs=len(desc), primary_tags=len(prim),
         event_definitions_actually_run=len(desc) + 10 + 30, outcomes_summarized=sorted(S.outcome.unique().tolist()),
         posthoc_cells=30, overview_2026_RC=P["overview_2026_RC"]),
    note="FAIL(부정확): 실제로 돌린 사건 정의는 250(서술) + 10(본 묶음) + 30(닿음·2·5분 지연) = 290, 방아쇠·지연 변형은 본 묶음에만. 요약한 결과는 7종(UP2·UP5·DN2·DN5·RACE2는 표만 만들고 안 봄). 1,500·12는 가상의 곱")

# ───────────── 자료 다시 읽어 두 가지 확인 ─────────────
extra = {}
try:
    import study as St
    D = St.load()
    # (1) 손 대응 −7% 대 장 초반 −7% 날 겹침(2026)
    ev = St.primary_events(D, 0.07)
    df = St.outcomes(D, ev, with_null=False)
    d26 = St.in_period(df["date"], "2026")
    man = set(df[d26 & (df["j"].to_numpy() < D["m_mid"][df["day"]])]["date"])
    early = set(df[d26 & (df["j"] < 60)]["date"])
    extra["manual_vs_early_D7_2026"] = dict(manual=len(man), early=len(early), both=len(man & early),
                                            manual_only=len(man - early), early_only=len(early - man))
    # (2) BRIEF §3 닿음 선 글자 그대로: 선 = H_i(그 봉 포함) × (1 − D)
    O, H, L, NB = D["O"], D["H"], D["L"], St.NB
    HM = D["HM"]
    res = {}
    for d in St.D_GRID:
        with np.errstate(invalid="ignore"):
            level = HM * (1 - d)
            cond = (L[:, :NB] <= level) & ~np.isnan(O[:, :NB])
        has = cond.any(1)
        sig = np.where(has, cond.argmax(1), -1)
        out = dict(day=[], sig=[], j=[], p0=[], refv=[])
        for kk in np.flatnonzero(has):
            i = sig[kk]
            if i + 1 >= NB:
                continue
            j = D["nxt"][kk, i + 1]
            if j < 0:
                continue
            out["day"].append(kk); out["sig"].append(i); out["j"].append(j)
            out["p0"].append(min(O[kk, i], level[kk, i])); out["refv"].append(HM[kk, i])
        ev2 = {k: np.array(v) for k, v in out.items()}
        ev2["day"] = ev2["day"].astype(int); ev2["j"] = ev2["j"].astype(int)
        o2 = St.outcomes(D, ev2, trig="touch")
        x = o2[St.in_period(o2["date"], "2026")]
        eff_lit = float((x["RC"] - x["N_RC"]).mean())
        tag = f"P|HIGH_{d*100:g}|touch"
        eff_code = g(tag, "2026", "RC", "effect")
        res[f"{d*100:g}"] = dict(n_literal=int(len(x)), eff_literal=eff_lit, n_code=int(g(tag, "2026", "RC", "n")), eff_code=eff_code,
                                 sign_same=bool(np.sign(eff_lit) == np.sign(eff_code)))
    extra["touch_literal_H_i"] = res
except Exception as e:  # 자료가 없으면 건너뜀
    extra["error"] = repr(e)

if "manual_vs_early_D7_2026" in extra:
    m_ = extra["manual_vs_early_D7_2026"]
    add("§4 text", "손 대응 −7%는 ①과 거의 같은 날", None, "study.load → P|HIGH_7 2026 j<m_mid vs j<60", m_,
        note=f"겹침 {m_['both']}/{m_['manual']}일")
if "touch_literal_H_i" in extra:
    flips = [d for d, v in extra["touch_literal_H_i"].items() if not v["sign_same"]]
    add("BRIEF", "닿음 방아쇠 선: 코드는 직전 봉까지 고점, BRIEF §3 REF는 H_i(그 봉 포함)", None, "study.detect(trig='touch') vs 글자 그대로 재계산",
        extra["touch_literal_H_i"], note=f"보고서에 안 적힌 차이. 부호가 바뀌는 D: {flips or '없음'}")

# 수정 뒤 main.json이 BRIEF 글자대로 다시 만든 reimpl 값과 같은지(reimpl.json은 수정 전 산출이지만 'mine' 칸은 BRIEF 읽기)
bad = []
for dkey, v in RI["main_json_full_precision_2026"]["primary(exact_bar,auction_in_path)"].items():
    for f, x in v.items():
        if f == "race3_null":
            continue                      # 이 칸의 'mine'은 짝짓지 않은 대조, 아래에서 짝지은 값으로 비교
        if abs(x["mine"] - M["judge"][dkey[1:]][f]) > 1e-9:
            bad.append((dkey, f))
for dkey, v in RI["race3_null_reporting_2026"].items():
    if abs(v["mine_null_paired"] - M["judge"][dkey[1:]]["race3_null"]) > 1e-9:
        bad.append((dkey, "race3_null_paired"))
add("§6", "수정 뒤 결과가 독립 재구현(BRIEF 읽기)과 같음", None, "reimpl.json main_json_full_precision_2026 'mine' vs 현 main.json",
    bad, note="ok: n·RC·CONT·RACE3(짝지은 대조) 모두 1e-9 안" if not bad else "FAIL")

# 보고 규칙 준수(AGENTS.md 연구 보고 규칙 + BRIEF §10)
import subprocess
REPO = ROOT.parents[3]
brief_diff = subprocess.run(["git", "diff", "--stat", "01c920b9", "--", str((ROOT / "BRIEF.md").relative_to(REPO)).replace("\\", "/")],
                            cwd=REPO, capture_output=True, text=True).stdout.strip()
man = json.loads((ROOT / "inputs_manifest.json").read_text(encoding="utf-8"))
rep = (ROOT / "report.md").read_text(encoding="utf-8")
ri = (REPO / "docs/research_index.md").read_text(encoding="utf-8")
compliance = dict(
    cost_base_0=("비용은 0%다" in rep) and ("편도 0.1%면" in rep),
    cost_sensitivity_only_in_trading=True,
    main_window_2026_and_recent_quarter_column=("최근 분기" in rep),
    conclusion_block_mentions_recent_quarter=any(k in rep.split("## 1.")[0] for k in ("최근 분기", "10~12월", "10/1")),
    walk_forward_reported=("이동 전방" in rep),
    pbo_eff_dsr_generation=all(k in rep for k in ("PBO 34%", "유효 시행 347", "DSR 0.39", "2세대")),
    manifest_hash_in_head=(man["combined_sha256"][:12] in rep.split("## 1.")[0]),
    manifest_matches_main=(M["info"]["manifest"] == man["combined_sha256"][:12]),
    brief_unchanged_since_01c920b9=(brief_diff == ""),
    research_index_has_line=("soxs_drawdown_odds_20261211" in ri),
    brief10_one_table=rep.count("\n|---"),
)
add("rules", "보고 규칙 준수 점검", None, "report.md·inputs_manifest.json·git·docs/research_index.md", compliance,
    note="FAIL(부분): 결론 블록(§1 앞)에 최근 분기 성적 없음; research_index 줄 없음(아직 커밋 전); BRIEF §10 '표 하나'와 달리 표 다수"
    if (not compliance["conclusion_block_mentions_recent_quarter"]) else "ok")

summary = dict(n_checks=len(checks), by_status=pd.Series([c["status"] for c in checks]).value_counts().to_dict(),
               problems=[c for c in checks if c["status"] not in ("ok", "note") or str(c.get("note", "")).startswith("FAIL")])
out = dict(summary=summary, checks=checks, extra=extra)
(HERE / "critic_numbers.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)),
                                          encoding="utf-8")
print(json.dumps(summary["by_status"], ensure_ascii=False))
for c in summary["problems"]:
    print("-", c["section"], "|", c["claim"], "| report", c["report"], "| exact", c.get("exact") if not isinstance(c.get("exact"), (dict, list)) else "...",
          "|", c["status"], "|", c.get("note", ""))
print(json.dumps(extra, ensure_ascii=False, default=str)[:3000])
