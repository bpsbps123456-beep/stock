"""T1·T3·S1c 튼튼함(1~7). 출력 ../../results/verify/robust.json"""
import json
from robust_base import *
days, A, S, met = load(); D = len(days); rng = np.random.default_rng(777)
x, rn, r10, on3 = (A[k] for k in ("x", "r_next", "r_1000", "on3")); on3 = on3[:, None]
S22 = {k: v & (days <= "2026-12-22") for k, v in S.items()}
base = rn[:, :3].mean(1)
E3 = np.mean([x >= h for h in TH], 0)
R = {}; ALL = {}                                              # ALL: 본 설정들의 하루 차이(자기 기준과의 차이, 탭과의 차이)
cw = lambda v, SS=S: {k: round(cum(v[s]), 1) for k, s in SS.items()}
tt = lambda d: round(float(d.mean() / d.std(ddof=1) * np.sqrt(len(d))), 2) if d.std() > 0 else 0.0
def mix(e, early, K=3, on=1.0, r=rn):
    w = on * e[:, :K]; return (w * early[:, :K] + (1 - w) * r[:, :K]).mean(1)
def reg(name, v, b=base): ALL[name] = (v, b)
T1 = mix(E3, r10); T3 = mix(E3, r10, on=on3); S1c = mix(E3, 0 * r10)
R["재현"] = {n: cw(v) for n, v in dict(탭=base, T1=T1, T3=T3, S1c=S1c).items()}
R["비용0_평균하루차이_t"] = {n: {k: {"mean%p": round((v - base)[s].mean() * 100, 3), "t": tt((v - base)[s])} for k, s in S.items()} for n, v in dict(T1=T1, T3=T3, S1c=S1c).items()}
# (1) 시각: 요청한 표 + 5분 간격 전부
tab = {}; allt = {}
for j, tm in enumerate(TIMES):
    r = A["R5"][:, :, j]
    v1, v3, va = mix(E3, r), mix(E3, r, on=on3), r[:, :3].mean(1)
    reg(f"T1@{tm}", v1); reg(f"T3@{tm}", v3)
    row = {"T1": cw(v1, S22), "T3": cw(v3, S22), "3종목 모두 그 시각": cw(va, S22), "T1−탭 t": {k: tt((v1 - base)[s]) for k, s in S22.items()}}
    allt[tm] = row
    if tm in ("09:35", "09:45", "09:55", "10:00", "10:30", "11:00", "12:00", "16:00"): tab[tm] = row
v = mix(E3, A["r_dclose"]); tab["일봉 종가"] = {"T1": cw(v, S22), "T3": cw(mix(E3, A["r_dclose"], on=on3), S22)}
R["1_시각표(12/22까지)"] = {"탭": cw(base, S22), "S1c": cw(S1c, S22), **tab}
R["1_5분간격_78칸"] = {}
for r in ("T1", "T3"):
    for k in ("H2", "N2w", "11월", "12월"):
        q = np.array([allt[t][r][k] for t in TIMES]); i = TIMES.index("10:00")
        R["1_5분간격_78칸"][f"{r}|{k}"] = {"10:00": q[i], "순위": int((q > q[i]).sum() + 1), "최고": [TIMES[int(q.argmax())], q.max()], "중앙": round(float(np.median(q)), 1), "최저": [TIMES[int(q.argmin())], q.min()], "09:45~10:15 평균": round(float(q[TIMES.index("09:45"):TIMES.index("10:15") + 1].mean()), 1), "10:30~16:00 중앙": round(float(np.median(q[TIMES.index("10:30"):])), 1), "탭보다 높은 칸": int((q > cum(base[S22[k]])).sum())}
R["1_경로"] = {t: [allt[t]["T1"]["H2"], allt[t]["T1"]["N2w"]] for t in TIMES}
# (2) 문턱·정의
ret2 = np.expm1(A["ret2"]); sig = A["ret1"] / A["sd20"]
defs = {**{f"하루 {h}%": x >= h / 100 for h in range(2, 16)}, **{f"2일 {h}%": ret2 >= h / 100 for h in (3, 4, 5, 6, 7, 8, 10, 12, 15, 20)},
        **{f"{h}σ": sig >= h for h in (1.0, 1.5, 2.0, 2.5)}, **{f"전날 밤사이 갭 {h}%": A["on"] >= h / 100 for h in (1, 2, 3, 4, 5)},
        **{f"진입일 갭 {h}%": A["gap_open"] >= h / 100 for h in (1, 2, 3, 4, 5)}, **{f"전날 장중 {h}%": A["intra"] >= h / 100 for h in (3, 5, 7)}}
tb = {}
for n, f in defs.items():
    v1, v3, vs = mix(f * 1., r10), mix(f * 1., r10, on=on3), mix(f * 1., 0 * r10)
    for z, v in (("T1", v1), ("T3", v3), ("S1c", vs)): reg(f"{z}|{n}", v)
    tb[n] = {"비율": {k: round(float(f[S[k], :3].mean()), 2) for k in ("H2", "N2w")}, "T1": cw(v1), "T3": cw(v3), "S1c": cw(vs), "T1−탭 t": {k: tt((v1 - base)[S[k]]) for k in ("H2", "N2w")}}
R["2_정의표"] = tb
R["2_요약"] = {k: {z: f"{sum(tb[n][z][k] > cum(base[S[k]]) for n in tb)}/{len(tb)}" for z in ("T1", "T3", "S1c")} for k in S}
# T3 온도계 창·문턱
mt = {}
for (h, w), m in met.items():
    o = (m < 0).astype(float)[:, None]; v = mix(E3, r10, on=o); reg(f"T3|표시{h:.0%}|W{w}", v); mt[f"온도계 {h:.0%} W{w}"] = {**cw(v), "켜진 비율": round(float(o.mean()), 2)}
    # 반대 온도계(양수일 때만)
    if h == .05 and w in c.WS: mt[f"반대로(양수일 때만) W{w}"] = cw(mix(E3, r10, on=1 - o))
R["2_온도계표"] = mt
# (3) 종목 수
kk = {}
for K in (1, 2, 3, 4, 5, 7, 10):
    b = rn[:, :K].mean(1); vs = {"T1": mix(E3, r10, K), "T3": mix(E3, r10, K, on3), "S1c": mix(E3, 0 * r10, K)}
    for z, v in vs.items():
        if K != 3: reg(f"{z}|K{K}", v, b)
    kk[K] = {"탭": cw(b), **{z: cw(v) for z, v in vs.items()}, "T1−탭 t": {k: tt((vs["T1"] - b)[s]) for k, s in S.items()}}
kk["순위별"] = {i + 1: {"탭": cw(rn[:, i]), "T1": cw(E3[:, i] * r10[:, i] + (1 - E3[:, i]) * rn[:, i])} for i in range(5)}
R["3_종목수"] = kk
# (4) 실행 판: C1 열 j = 09:30+j분 봉 종가
C1 = A["C1"].copy(); C1[:, :, 0] = np.nan_to_num(C1[:, :, 0])  # HLT 10/30은 09:31 첫 체결이라 그 값으로 산 것으로 둔다
b31 = 1 + C1[:, :, 0]; x55 = (1 + C1[:, :, 24]) / b31 - 1; x00 = (1 + C1[:, :, 29]) / b31 - 1; n31 = (1 + rn) / b31 - 1
ex = {}
for n, (e10, r) in {"09:31 매수, 급등 09:55, 나머지 다음 시가": (x55, n31), "09:31 매수, 급등 10:00": (x00, n31), "시가 매수, 급등 09:55": (C1[:, :, 24], rn)}.items():
    b = r[:, :3].mean(1); v1 = mix(E3, e10, r=r); v3 = mix(E3, e10, on=on3, r=r); vs = mix(E3, 0 * e10, r=r)
    ex[n] = {"탭": cw(b), "T1": cw(v1), "T3": cw(v3), "S1c": cw(vs), "T1−탭 t": {k: tt((v1 - b)[s]) for k, s in S.items()}}
    reg(f"T1|{n}", v1, b); reg(f"T3|{n}", v3, b)
R["4_실행"] = ex
# (5) 날짜·종목 의존
dd = {}
for k in ("H2", "N2w", "11월", "12월", "7~10월"):
    s = np.where(S[k])[0]; o = {}
    for z, v in (("T1", T1), ("T3", T3), ("S1c", S1c)):
        for m in (1, 2, 3, 5):
            by_v, by_b, by_d = (s[np.argsort(-u[s])[m:]] for u in (v, base, v - base))
            by_l = s[np.argsort((v - base)[s])[m:]]
            o[f"{z}|{m}일"] = {"규칙의 최고일을 둘 다 뺌": [round(cum(v[by_v]), 1), round(cum(base[by_v]), 1)], "탭의 최고일을 둘 다 뺌": [round(cum(v[by_b]), 1), round(cum(base[by_b]), 1)], "각자 최고일 뺌": [round(cum(v[by_v]), 1), round(cum(base[by_b]), 1)],
                                "차이의 최고일을 둘 다 뺌": [round(cum(v[by_d]), 1), round(cum(base[by_d]), 1)], "차이의 최악일을 둘 다 뺌": [round(cum(v[by_l]), 1), round(cum(base[by_l]), 1)]}
        d = (v - base)[s]; o[f"{z}|차이"] = {"합%p": round(d.sum() * 100, 1), "양수일": int((d > 1e-12).sum()), "음수일": int((d < -1e-12).sum()), "중앙(0아닌날)%p": round(float(np.median(d[abs(d) > 1e-12])) * 100, 2) if (abs(d) > 1e-12).any() else None,
                                  "큰날": [[days[i], round((v - base)[i] * 100, 1), [f"{A['ticker'][i, j]}({x[i, j]*100:.0f}%)" for j in range(3) if E3[i, j] > 0]] for i in s[np.argsort(-d)[:5]]], "나쁜날": [[days[i], round((v - base)[i] * 100, 1)] for i in s[np.argsort(d)[:5]]]}
    tk = A["ticker"][s][:, :3]; con = E3[s, :3] * (r10[s, :3] - rn[s, :3]) / 3; own = (E3[s, :3] * r10[s, :3] + (1 - E3[s, :3]) * rn[s, :3]) / 3
    def drop(t):
        u = tk != t; return [round(cum((own * u).sum(1)), 1), round(cum((rn[s, :3] / 3 * u).sum(1)), 1)]
    uq = np.unique(tk.astype(str)); cd = {t: con[tk == t].sum() for t in uq}; co = {t: own[tk == t].sum() for t in uq}; res = {t: drop(t) for t in uq}
    bd, bo = max(cd, key=cd.get), max(co, key=co.get); worst = min(uq, key=lambda t: res[t][0] - res[t][1])
    o["종목"] = {"종목 수": len(uq), "차이 기여 최고": [bd, round(cd[bd] * 100, 1), "뺀 T1/탭", res[bd]], "T1 기여 최고": [bo, round(co[bo] * 100, 1), "뺀 T1/탭", res[bo]], "빼면 T1−탭이 가장 작아지는 종목": [worst, res[worst]], "차이 기여 상위5": [[t, round(cd[t] * 100, 1)] for t in sorted(cd, key=cd.get)[::-1][:5]]}
    dd[k] = o
R["5_의존"] = dd
# (6) 분해: 차이 = 비율(수준) + 날짜 고르기 + 종목 고르기
g = r10[:, :3] - rn[:, :3]; e3 = E3[:, :3]; dc = {}
N = 5000
for k in ("H2", "N2w", "11월", "12월", "7~10월"):
    s = np.where(S[k])[0]; o = {}
    for z, w in (("T1", e3[s]), ("T3", (on3 * e3)[s])):
        G, n = g[s], len(s); lv, dm = w.mean(), w.mean(1); tot = (w * G).mean(1).sum()
        a = n * lv * G.mean(); b_ = (dm * G.mean(1)).sum() - a; c_ = tot - a - b_
        real = cum((w * r10[s, :3] + (1 - w) * rn[s, :3]).mean(1)); X10, XN = r10[s, :3], rn[s, :3]
        pct = lambda v: round(float((v < real - 1e-9).mean() * 100 + (abs(v - real) <= 1e-9).mean() * 50), 1)
        f = lambda we: (np.prod(1 + (we * X10 + (1 - we) * XN).mean(2), 1) - 1) * 100
        o1 = np.argsort(rng.random((N, n, 3)), 2); within = f(w[np.arange(n)[None, :, None], o1])
        o2 = np.argsort(rng.random((N, n)), 1); dayiid = f(w[o2]); dblk = f(np.stack([w[c.block_perm(n, rng)] for _ in range(N)]))
        pool = w.reshape(-1); both = f(pool[np.argsort(rng.random((N, 3 * n)), 1)].reshape(N, n, 3))
        wm = np.repeat(dm[:, None], 3, 1); dayonly = cum((wm * X10 + (1 - wm) * XN).mean(1)); con = cum((lv * X10 + (1 - lv) * XN).mean(1))
        o[z] = {"규칙": round(real, 1), "탭": round(cum(base[s]), 1), "먼저 판 비율": round(float(lv), 3), "차이 합%p": round(tot * 100, 1), "= 매일 같은 비율": round(a * 100, 1), "+ 어느 날": round(b_ * 100, 1), "+ 어느 종목": round(c_ * 100, 1),
                "누적: 매일 3종목 같은 비율로 일찍": round(con, 1), "누적: 날 고르기만(그날 비율을 3종목에 고르게)": round(dayonly, 1), "3종목 모두 매일 10:00": round(cum(X10.mean(1)), 1),
                "같은 날 안 섞기": {"중앙": round(float(np.median(within)), 1), "백분위": pct(within)}, "날짜 섞기(낱날)": {"중앙": round(float(np.median(dayiid)), 1), "백분위": pct(dayiid)}, "날짜 섞기(5일 묶음)": {"중앙": round(float(np.median(dblk)), 1), "백분위": pct(dblk)}, "모두 섞기": {"중앙": round(float(np.median(both)), 1), "백분위": pct(both)}}
    any_ = np.mean([(x[:, :3] >= h).any(1) for h in TH], 0)[:, None] * np.ones((1, 3))
    va = (any_ * r10[:, :3] + (1 - any_) * rn[:, :3]).mean(1); vb = (on3 * any_ * r10[:, :3] + (1 - on3 * any_) * rn[:, :3]).mean(1)
    oth = np.clip(any_ - e3, 0, 1); vo = (oth * r10[:, :3] + (1 - oth) * rn[:, :3]).mean(1)
    o["급등 하나라도 있는 날 3종목 모두 일찍"] = {"누적": round(cum(va[s]), 1), "먼저 판 비율": round(float(any_[s].mean()), 2), "온도계 음수일 때만": round(cum(vb[s]), 1)}
    o["같은 날의 급등 아닌 종목만 일찍"] = round(cum(vo[s]), 1)
    u = x[s, :3] >= .06; anyd = u.any(1, keepdims=True) & ~u; h = lambda m: [round(float(G_[m].mean() * 100), 2) if m.any() else None for G_ in (g[s], r10[s, :3], rn[s, :3])] + [int(m.sum())]
    o["6% 문턱: [10:00−다음시가, 10:00까지, 다음시가까지, 건수]"] = {"급등": h(u), "같은 날 비급등": h(anyd), "급등 없는 날": h(~u & ~u.any(1, keepdims=True))}
    dc[k] = o
R["6_분해"] = dc
reg("급등 있는 날 모두 일찍", va); reg("급등 있는 날 모두 일찍+온도계", vb); reg("모두 10:00", r10[:, :3].mean(1)); reg("T1", T1); reg("T3", T3); reg("S1c", S1c)
np.savez(TMP, names=np.array(list(ALL)), V=np.array([a for a, _ in ALL.values()]), B=np.array([b for _, b in ALL.values()]), days=days.astype(str), base=base)
json.dump(R, open(os.path.join(OUT, "robust.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print("설정", len(ALL))
for k, v in R.items():
    print("##", k)
    for a, b in v.items(): print("  ", a, json.dumps(b, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
