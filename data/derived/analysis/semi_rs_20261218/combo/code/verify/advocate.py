"""10세대 반박 검증(사용자 편): 초안이 버린 변곡점·죽은 자식·잦은 교체를 60개 설정으로 다시 본다. 7~10월로 고르고 11월 이후로 확인.
출력 ../../results/verify/advocate.json. 실행: py -W ignore verify/advocate.py"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import combo as c  # noqa: E402
import add  # noqa: E402
sys.path.insert(0, os.path.abspath(os.path.join(c.F, "..", "..", "..", "..")))
import watchlist  # noqa: E402

rng = np.random.default_rng(1)
p = pd.read_parquet(os.path.join(c.CA, "panel.parquet"))
D = c.build(p)
dy, n = D["days"], len(D["days"])
S = {k: (dy >= a) & (dy <= b) for k, (a, b) in c.WINS.items()}
OW = ("7~10월", "N2w", "11월", "12월", "H2")
x, rn, r10, base, surge, ew = D["x"], D["rn"], D["r10"], D["base"], D["surge"], D["ew"]
xx = np.nan_to_num(x)
E20 = np.mean([xx >= h for h in c.TH], 0)                     # 24:00에 먼저 파는 정도, 상위 20
MIX = E20 * r10 + (1 - E20) * rn                              # T1식 종목 수익
T1 = MIX[:, :3].mean(1)
a0 = D["a"]
T3 = a0 * T1 + (1 - a0) * base
S1c = c.combo(D, *c.RULES["S1c"])
K1 = c.combo(D, *c.RULES["K1"])
g = p[p["rank"] <= 20].set_index(["e", "rank"]).ticker.reindex(pd.MultiIndex.from_product([dy, range(1, 21)])).to_numpy().reshape(-1, 20)
out = {"설정 수": {}, "기준": {}}
R, EXP, REF = {}, {}, {}


def reg(name, r, ex=None, ref="탭"):
    R[name], EXP[name], REF[name] = r, (np.ones(n) if ex is None else ex), ref


# (a) 금리: 계열 3 × 규칙 2(반전 뒤 5일 쉬기 / 마지막 충격이 긴축이면 쉬기) × 시차 4 = 24
q = pd.read_csv(os.path.join(c.RES, "rates.csv"), index_col=0)
pos = {d: i for i, d in enumerate(q.index)}
dec = np.array([pos[d] - 1 for d in dy])


def shock(col):
    s = q[col].ffill()
    d5 = s.diff(5)
    z = (d5 / d5.rolling(60).std().shift(1)).to_numpy()
    sg = np.where(np.abs(np.nan_to_num(z)) >= 1, np.sign(np.nan_to_num(z)), 0)
    last, flip, st = 0, np.zeros(len(sg)), np.zeros(len(sg))
    for i, v in enumerate(sg):
        if v and last and v != last:
            flip[i] = v
        if v:
            last = v
        st[i] = last
    return sg, flip, st


assert np.array_equal(shock("ff_dec27")[0][dec], D["sg"])
flips = {}
for col, nm in (("ff_dec27", "27년12월물"), ("ff_jun27", "27년6월물"), ("y5", "5년물")):
    sg, fl, st = shock(col)
    flips[nm] = fl[dec]
    out.setdefault("반전일", {})[nm] = {k: [str(d) for d, f in zip(dy, fl[dec]) if f == v and d >= "2026-07-01"] for k, v in (("긴축→완화", -1), ("완화→긴축", 1))}
    for l in (1, 3, 5, 10):
        m = 1. - c.after(fl[dec] != 0, l)
        reg(f"a|{nm}|반전 뒤 5일 쉬기|{l}", m * base, m)
        ls = np.r_[np.zeros(l), st[dec][:-l]]
        m = np.where(ls > 0, 0., 1.)
        reg(f"a|{nm}|긴축 상태면 쉬기|{l}", m * base, m)

# (b) 변곡 뒤 기억 지우기: 신호 3 × (온도계 T3, 쉬기 K1) = 6
tn = D["turn"]
sig = {"27년12월물 반전": flips["27년12월물"] != 0, "5년물 반전": flips["5년물"] != 0, "QQQ 변곡 시작": (tn > 0) & ~np.r_[False, tn[:-1] > 0]}
lb = np.log1p(base)
for nm, h in sig.items():
    last = np.maximum.accumulate(np.where(h, np.arange(n), 0))
    a, k = np.zeros(n), np.ones(n)
    for s in range(3, n):
        on = []
        for W in c.WS:
            v = surge[max(0, s - W - 1, last[s]):max(0, s - 1)]
            on.append(np.isfinite(v).any() and np.nanmean(v) < 0)
        a[s] = np.mean(on)
        kk = []
        for L in c.LS:
            v = lb[max(0, s - 1 - L, last[s]):max(0, s - 1)]
            kk.append(1. if len(v) < 2 else float(v.sum() > 0))
        k[s] = np.mean(kk)
    reg(f"b|{nm}|온도계 T3 새로 시작", a * T1 + (1 - a) * base, ref="T3")
    reg(f"b|{nm}|쉬기 K1 새로 시작", k * base, k, ref="K1")

# (c) 죽은 업종 빼기: 창 5·10 × 현금/채움 × 탭/T1 = 8
sec = {t: r[0] for t, r in watchlist.COMPANY_PROFILES.items()}
G = np.array([[sec.get(t, f"미등록:{t}") for t in row] for row in g])
out["업종 미등록 종목"] = sorted({t for row in g[S["H2"]] for t in row if t not in sec})
exc = rn - ew[:, None]


def weights(bad, fill):
    ok = ~bad
    return (ok & (np.cumsum(ok, 1) <= 3)) / 3 if fill else np.where(np.arange(20) < 3, ok / 3, 0.)


out["빠진 업종"] = {}
for W in (5, 10):
    bad = np.zeros((n, 20), bool)
    cut = {}
    for s in range(W + 1, n):
        gg, ee = G[s - W - 1:s - 1, :10].ravel(), exc[s - W - 1:s - 1, :10].ravel()
        dead = {u for u in set(gg) if (gg == u).sum() >= W and ee[gg == u].mean() < 0}
        bad[s] = np.isin(G[s], list(dead))
        if dy[s] >= "2026-11-02":
            for t in G[s, :3][bad[s, :3]]:
                cut[t] = cut.get(t, 0) + 1
    out["빠진 업종"][str(W)] = cut
    for fill in (False, True):
        w = weights(bad, fill)
        t = "채움" if fill else "현금"
        reg(f"c|업종 {W}일|{t}|탭", (w * rn).sum(1), w.sum(1))
        reg(f"c|업종 {W}일|{t}|T1", (w * MIX).sum(1), w.sum(1), ref="T1")

# (d) 전날도 상위 3이던 종목: 현금·채움·24:00 매도 = 3
rep = np.zeros((n, 20), bool)
for s in range(1, n):
    rep[s] = np.isin(g[s], g[s - 1, :3])
out["연속 종목 수(상위 3)"] = {k: int(rep[S[k], :3].sum()) for k in OW}
dd = {}
for k in OW:
    z = S[k]
    f = rep[z, :3]
    dd[k] = {"연속_다음시가%": float(rn[z, :3][f].mean() * 100), "새로_다음시가%": float(rn[z, :3][~f].mean() * 100), "연속_24:00%": float(r10[z, :3][f].mean() * 100)}
out["연속 대 새로"] = dd
for fill in (False, True):
    w = weights(rep, fill)
    reg(f"d|연속 빼기|{'채움' if fill else '현금'}", (w * rn).sum(1), w.sum(1))
reg("d|연속만 24:00 매도", np.where(rep, r10, rn)[:, :3].mean(1))

# (f) 먼저 판 돈 다시 쓰기 4 + 한국 24:00을 서머타임까지 맞춘 T1 1 = 5
b1 = pd.concat([pd.read_parquet(os.path.join(c.F, "cache", *z)) for z in (("exit", "bars1m_open.parquet"),)])
b1 = b1[b1.symbol.isin(set(g.ravel()))]
b1["d"] = b1.t.dt.strftime("%Y-%m-%d")
b1["m"] = b1.t.dt.hour * 60 + b1.t.dt.minute - 570
pv = b1[b1.m < 30].pivot_table(index=["d", "symbol"], columns="m", values="c").reindex(columns=range(30)).ffill(axis=1)
op = b1[b1.m >= 0].sort_values("t").groupby(["d", "symbol"]).o.first()                 # 09:30 봉이 없으면 첫 체결 봉


def rel(minute):
    """[일, 20] 시가 대비 minute번째 1분봉 종가."""
    ix = pd.MultiIndex.from_arrays([np.repeat(dy, 20), g.ravel()])
    return (pv[minute].reindex(ix).to_numpy() / op.reindex(ix).to_numpy() - 1).reshape(-1, 20)


H2 = S["H2"]
chk = np.abs(rel(29)[H2][:, :3] - r10[H2][:, :3])
out["1분봉 대조(상위 3, 10:00)"] = {"최대차%p": float(np.nanmax(chk) * 100), "결측": int(np.isnan(chk).sum())}
for ms, lab in ((19, "09:50"), (27, "09:58")):
    sell, buy = np.nan_to_num(rel(ms)), rel(ms + 1)
    fwd = np.where(np.isfinite(buy), (1 + rn) / (1 + buy) - 1, 0.)
    for how in ("남은 상위 3에", "다음 순위 비급등에"):
        v = np.zeros(n)
        for h in c.TH:
            sg_ = xx >= h
            for s in range(n):
                f = sg_[s, :3]
                r = np.where(f, sell[s, :3], rn[s, :3])
                cash = (1 + sell[s, :3][f]) / 3
                tot = r.sum() / 3
                tg = np.where(~f)[0] if how == "남은 상위 3에" else 3 + np.where(~sg_[s, 3:])[0][:f.sum()]
                if len(cash) and len(tg):
                    tot += cash.sum() * fwd[s, tg].mean()
                v[s] += tot / 4
        v[~H2] = np.nan
        reg(f"f|{lab}에 팔아 {how}", v, ref="T1")
b5 = pd.read_parquet(os.path.join(c.F, "cache", "exit", "bars5m_ext.parquet"), columns=["symbol", "t", "c"])
b5 = b5[b5.symbol.isin(set(g[H2][:, :3].ravel()))]
mm = b5.t.dt.hour * 60 + b5.t.dt.minute
b5 = b5[(mm >= 570) & (mm < 660)].assign(d=lambda z: z.t.dt.strftime("%Y-%m-%d"))
l5 = b5.sort_values("t").groupby(["d", "symbol"]).c.last()
r11 = r10[:, :3].copy()
for s in np.where(H2)[0]:
    if pd.Timestamp(dy[s] + " 23:59", tz="Asia/Seoul").tz_convert("America/New_York").hour == 10:      # 서머타임이면 한국 24:00 = 11:00 ET
        for j in range(3):
            if (dy[s], g[s, j]) in l5.index:
                r11[s, j] = l5[(dy[s], g[s, j])] / op[(dy[s], g[s, j])] - 1
out["서머타임 날 수(7월 이후)"] = int(sum(pd.Timestamp(d + " 23:59", tz="Asia/Seoul").tz_convert("America/New_York").hour == 10 for d in dy[H2]))
v = (E20[:, :3] * r11 + (1 - E20[:, :3]) * rn[:, :3]).mean(1)
v[~H2] = np.nan
reg("f|T1을 실제 한국 24:00에(여름 11:00 ET)", v, ref="T1")

# 앞 구간으로 고른 (a)·(d)를 T1 위에 = 2
best = lambda pre: max((k for k in R if k.startswith(pre)), key=lambda k: c.cum(R[k][S["7~10월"]]))
ka, kd = best("a|"), best("d|")
reg(f"g|{ka[2:]} + T1", EXP[ka] * T1, EXP[ka], ref="T1")
w = np.where(rep[:, :3], r10[:, :3], MIX[:, :3]) if "24:00" in kd else None
reg(f"g|{kd[2:]} + T1", w.mean(1) if w is not None else (weights(rep, "채움" in kd) * MIX).sum(1), EXP[kd], ref="T1")

# (e) 이동 전방: 격자(338)와 작은 메뉴(7) × 매달·매주 × 21·42·63 = 12
gd = pd.read_csv(os.path.join(c.RES, "grid_daily.csv"), index_col=0)
assert list(gd.index) == list(dy)
menus = {"격자338": gd.assign(T1=T1, T3=T3), "작은 메뉴7": pd.DataFrame({"탭": base, "24:00": r10[:, :3].mean(1), "S1c": S1c, "S1f": c.combo(D, *c.RULES["S1f"]), "K1": K1, "T1": T1, "T3": T3}, index=dy)}
wk = np.array([pd.Timestamp(str(d)).toordinal() - 1 for d in dy]) // 7
mo = np.array([d[:7] for d in dy])
picks = {}
for mn, M in menus.items():
    X = M.to_numpy()
    C = np.vstack([np.zeros(X.shape[1]), np.cumsum(np.log1p(X), 0)])
    for per, gr in (("매달", mo), ("매주", wk)):
        first = np.where(np.r_[True, gr[1:] != gr[:-1]])[0]
        for L in (21, 42, 63):
            r, pk = np.full(n, np.nan), []
            for j, s in enumerate(first):
                if dy[s] < "2026-09-01":
                    continue
                en = first[j + 1] if j + 1 < len(first) else n
                b = int((C[s - 1] - C[s - 1 - L]).argmax())
                r[s:en] = X[s:en, b]
                pk.append([str(dy[s]), M.columns[b], round(c.cum(r[s:en]), 1), round(c.cum(base[s:en]), 1), round(c.cum(T1[s:en]), 1)])
            reg(f"e|{mn}|{per}|{L}", r)
            picks[f"{mn}|{per}|{L}"] = pk
out["이동 전방 고른 것(시작일, 규칙, 수익, 탭, T1)"] = picks

# 정리
ref = {"탭": base, "T1": T1, "T3": T3, "S1c": S1c, "K1": K1, "R1c": c.combo(D, *c.RULES["R1c"]), "R2h": c.combo(D, *c.RULES["R2h"])}
out["기준"] = {k: {w: c.cum(v[S[w]]) for w in OW} for k, v in ref.items()}
out["기준 10월만"] = {k: c.cum(v[mo == "2026-10"]) for k, v in ref.items()}
for k in R:
    out["설정 수"][k[0]] = out["설정 수"].get(k[0], 0) + 1
out["설정 수"]["합계"] = len(R)
rows = {}
for k, r in R.items():
    b = ref[REF[k]]
    o = {}
    for w in OW:
        z = S[w] & np.isfinite(r)
        full = z.sum() == S[w].sum()
        o[w] = c.cum(r[z]) if full else None
        if full and w != "H2":
            o[w + "_비중"] = float(EXP[k][z].mean())
    z = S["N2w"]
    for bn, bb in (("탭", base), ("T1", T1)):
        d = (r - bb)[z]
        o[f"N2w_대{bn}"] = {"차이합%p": float(d.sum() * 100), "t": float(d.mean() / d.std(ddof=1) * np.sqrt(z.sum())) if d.std() > 0 else 0., "좋은3일빼면": float(np.sort(d)[:-3].sum() * 100)}
    e = EXP[k][z].mean()
    o["N2w_같은비중 탭"] = c.cum(base[z] * e)
    rows[k] = o
out["설정"] = rows
fams = {}
for f in "abcdefg":
    ks = [k for k in rows if k[0] == f and rows[k]["7~10월"] is not None]
    al = [k for k in rows if k[0] == f]
    fams[f] = {"수": len(al), "11월 이후 탭보다 높음": sum(rows[k]["N2w"] > out["기준"]["탭"]["N2w"] for k in al), "T1보다 높음": sum(rows[k]["N2w"] > out["기준"]["T1"]["N2w"] for k in al),
               "11월과 12월 모두 탭 이상": [k for k in al if rows[k]["11월"] >= out["기준"]["탭"]["11월"] and rows[k]["12월"] >= out["기준"]["탭"]["12월"]],
               "11월과 12월 모두 T1 초과": [k for k in al if rows[k]["11월"] > out["기준"]["T1"]["11월"] + 1e-9 and rows[k]["12월"] > out["기준"]["T1"]["12월"] + 1e-9]}
    if ks:
        bk = max(ks, key=lambda k: rows[k]["7~10월"])
        fams[f]["7~10월 1위"] = {"규칙": bk, **{w: rows[bk][w] for w in OW}}
        bn = max(ks, key=lambda k: rows[k]["N2w"])
        fams[f]["11월 이후 1위(사후)"] = {"규칙": bn, **{w: rows[bn][w] for w in OW}, "7~10월 순위": 1 + sum(rows[k]["7~10월"] > rows[bn]["7~10월"] for k in ks)}
        if len(ks) > 5:
            fams[f]["순위상관 7~10월 대 11월 이후"] = float(pd.Series([rows[k]["7~10월"] for k in ks]).corr(pd.Series([rows[k]["N2w"] for k in ks]), method="spearman"))
out["묶음"] = fams
# 금리 규칙: 24개 중 최고의 우연 수준. 켜고 끈 날을 5일 묶음으로 같은 순서로 섞기
ak = [k for k in rows if k[0] == "a"]
nul = {}
for w in ("7~10월", "N2w"):
    ix = np.where(S[w])[0]
    m = np.array([EXP[k][ix] for k in ak])
    real = np.array([c.cum(v * base[ix]) for v in m])
    mx = np.array([max(np.prod(1 + m[:, c.block_perm(len(ix), rng)] * base[ix], 1) - 1) * 100 for _ in range(3000)])
    nul[w] = {"실제 최고": float(real.max()), "섞은 최고 중앙": float(np.median(mx)), "백분위": float((mx < real.max()).mean() * 100), "24개 평균": float(real.mean())}
out["금리 24개 최고의 우연 대조"] = nul
# 24:00에 현금이 되는 돈
out["T1 24:00 현금 비중"] = {k: float(E20[S[k], :3].mean()) for k in OW}
json.dump(out, open(os.path.join(c.RES, "verify", "advocate.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
f1 = lambda v: "    -" if v is None else f"{v:+6.1f}"
print({k: v for k, v in out["설정 수"].items()})
for k, v in out["기준"].items():
    print(f"{k:40}", *[f1(v[w]) for w in OW])
for k, o in rows.items():
    print(f"{k:40}", *[f1(o[w]) for w in OW], "| 대탭 t", round(o["N2w_대탭"]["t"], 2), "3일뺌", round(o["N2w_대탭"]["좋은3일빼면"], 1), "| 대T1", round(o["N2w_대T1"]["차이합%p"], 1), round(o["N2w_대T1"]["t"], 2), "3일뺌", round(o["N2w_대T1"]["좋은3일빼면"], 1), "| 같은비중", round(o["N2w_같은비중 탭"], 1))
for k in ("반전일", "업종 미등록 종목", "빠진 업종", "연속 종목 수(상위 3)", "연속 대 새로", "1분봉 대조(상위 3, 10:00)", "서머타임 날 수(7월 이후)", "금리 24개 최고의 우연 대조", "T1 24:00 현금 비중", "기준 10월만"):
    print(k, json.dumps(out[k], ensure_ascii=False))
for k, v in fams.items():
    print(k, json.dumps(v, ensure_ascii=False))
for k, v in picks.items():
    print(k, [z for z in v if z[0] >= "2026-10-26" or "매달" in k])
