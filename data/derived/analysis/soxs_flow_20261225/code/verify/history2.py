"""history 후속: '승률 문턱 아래면 SOXL판' 절대 문턱 갈아타기를 BRIEF 합격 기준과 우연 대조로 시험한다(사후 추가 탐색 24가지)."""
import contextlib, io, json
with contextlib.redirect_stdout(io.StringIO()):
    from history import *  # noqa: F403

SPANS = {"7월": "2026-07-01", "11월": "2026-11-02", "12월": "2026-12-01"}
x_w, x_r, x_k = (tr.world == "L").to_numpy(), tr.rule.map(RULES.index).to_numpy(), tr.k.to_numpy()
x_p, x_e = tr.plan.to_numpy(), tr.exit.to_numpy()
order = list(order)


def fast(side, lo=0, det=False):
    val, free, took = np.ones((6, N)), [0] * 6, []
    for i in order:
        k, r = x_k[i], x_r[i]
        if k < lo or side[k] != x_w[i] or x_p[i] < free[r]:
            continue
        free[r] = x_e[i]; took.append(i)
        for q, v in PIECE[i]:
            val[r, q] *= v
    p = val.mean(0) - 1
    return (p, took) if det else p


IX = {s: DAYS.index(a) for s, a in SPANS.items()}
tot = lambda side: {s: float(np.prod(1 + fast(side, a)[a:]) - 1) for s, a in IX.items()}  # noqa: E731
Q = {}
Q["base"] = tot(np.zeros(N)); Q["allL"] = tot(np.ones(N))


def sides(w, thr, alt=1, lag=1):
    s = np.zeros(N)
    s[lag:] = np.where(np.nan_to_num(w[:-lag], nan=1) <= thr + 1e-9, alt, 0)
    return s


W = {n: roll(S, n) for n in (10, 20, 30)}
WL = {n: roll(L, n) for n in (10, 20, 30)}
week = pd.to_datetime(pd.Series(DAYS)).dt.to_period("W-FRI").astype(str).to_numpy()
b11 = fast(np.zeros(N), IX["11월"]); b7 = fast(np.zeros(N))
rows = []
for n in W:
    for thr in (.35, .4, .45, .5):
        for nm, alt in (("뒤집기", 1), ("쉬기", -1)):
            s = sides(W[n], thr, alt); t = tot(s); late = tot(sides(W[n], thr, alt, 2))
            p11 = fast(s, IX["11월"]); a = IX["11월"]
            loo = min(np.prod(1 + p11[a:][week[a:] != w]) - np.prod(1 + b11[a:][week[a:] != w]) for w in set(week[a:]))
            p7 = fast(s); a = 0
            loo7 = min(np.prod(1 + p7[week != w]) - np.prod(1 + b7[week != w]) for w in set(week))
            rows.append(dict(n=n, thr=thr, kind=nm, **{k: round(v, 4) for k, v in t.items()}, **{"늦춤" + k: round(v, 4) for k, v in late.items()},
                             share=round(float((s == alt).mean()), 3), sw=int((np.diff(s) != 0).sum()), loo11=round(float(loo), 4), loo7=round(float(loo7), 4)))
Q["rules"] = rows
# 우연: 상태 표를 통째로 밀기(원형). 24가지가 아니라 뒤집기 12가지의 최고값도 같이
flip = {(n, thr): sides(W[n], thr) for n in W for thr in (.35, .4, .45, .5)}
sh = list(range(10, N - 10))
end7 = lambda s: float(np.prod(1 + fast(s)) - 1)  # noqa: E731
sim = {k: np.array([end7(np.roll(s, j)) for j in sh]) for k, s in flip.items()}
real = {k: end7(s) for k, s in flip.items()}
Q["shift_p_7월"] = {f"{k[0]}건<={k[1]}": [round(real[k], 4), round(float((sim[k] >= real[k] - 1e-12).mean()), 3), round(float(np.median(sim[k])), 4)] for k in flip}
mx = np.max([sim[k] for k in sim], axis=0)
Q["shift_p_best_of_12"] = [round(max(real.values()), 4), round(float((mx >= max(real.values())).mean()), 3)]
r2 = np.random.default_rng(11)


def blocks(s):
    """같은 길이 토막들을 무작위 자리로(겹치지 않게)."""
    e = np.flatnonzero(np.diff(np.r_[0, s, 0])); lens = (e[1::2] - e[::2]).copy(); r2.shuffle(lens)
    rest = N - int(lens.sum()); cut = np.sort(r2.integers(0, rest + 1, len(lens))); o, at, pre = np.zeros(N), 0, 0
    for c, l in zip(cut, lens):
        at = c + pre; o[at:at + l] = 1; pre += l
    return o


Q["random_blocks_7월"] = {}
for k in ((20, .4), (20, .45), (30, .4)):
    z = np.array([end7(blocks(flip[k])) for _ in range(1000)])
    Q["random_blocks_7월"][f"{k[0]}건<={k[1]}"] = [round(real[k], 4), round(float((z >= real[k]).mean()), 4), round(float(np.quantile(z, .9)), 4)]
# 묶음별 기여: 뒤집은 날만 떼어 S판·L판·SOXX
con = {}
for k in ((20, .4), (20, .45), (30, .4)):
    s = flip[k]; pf = fast(s); lab = []
    for m in clusters(np.where(s == 1, 0., 1.), .5):
        a, b = m[0], m[1] + 1; on = np.flatnonzero(s[a:b] == 1) + a
        g = lambda p: round(float(np.prod(1 + p[on]) - 1), 4)  # noqa: E731
        dx = np.array([XX[i0 + q] / XX[i0 + q - 1] for q in on])
        lab.append(dict(first=DAYS[a], last=DAYS[b - 1], days=len(on), S=g(PS), L=g(PL), SOXX=round(float(np.prod(dx) - 1), 4),
                        L거래=[int(((L.k >= a) & (L.k < b) & np.isin(L.k, on)).sum()), round(float(L[np.isin(L.k, on)].ok.mean()), 3)]))
    con[f"{k[0]}건<={k[1]}"] = lab
Q["contrib"] = con
# 묶음 하나씩 빼기
drop = {}
for k in ((20, .4), (20, .45), (30, .4)):
    s = flip[k]
    for a, b in clusters(np.where(s == 1, 0., 1.), .5):
        z = s.copy(); z[a:b + 1] = 0; drop[f"{k[0]}건<={k[1]} {DAYS[a]} 빼기"] = {q: round(v, 4) for q, v in tot(z).items()}
Q["drop_one"] = drop
# 가격만의 갈아타기와 비교: SOXX 5일 상승폭 >= x면 L
Q["price_flip"] = {f"SOXX5>={t}": {q: round(v, 4) for q, v in tot(np.r_[0, (up5[:-1] >= t).astype(float)]).items()} for t in (0, .03, .05, .08)}
Q["L_when_low_and_up"] = {f"20건<={t} & SOXX5>0": {q: round(v, 4) for q, v in tot(sides(W[20], t) * np.r_[0, up5[:-1] > 0]).items()} for t in (.4, .45)}
# 부분 상관을 시기별·묶음 제외로
part = {}
ff = {h: pd.DataFrame([fwd(k, h) for k in range(N - h)]) for h in (5, 10)}
PER = {"전체": lambda d: True, "7~8월": lambda d: d < "2026-09-01", "9~10월": lambda d: "2026-09-01" <= d < "2026-11-01", "11~12월": lambda d: d >= "2026-11-01",
       "9/11~10/9 뺌": lambda d: not "2026-09-11" <= d <= "2026-10-09", "12/11~ 뺌": lambda d: d < "2026-12-11", "둘 다 뺌": lambda d: d < "2026-12-11" and not "2026-09-11" <= d <= "2026-10-09"}
for h in ff:
    for nm, f in PER.items():
        ok = np.array([f(DAYS[k]) and np.isfinite(W[20][k]) for k in range(N - h)])
        u, u2, w = up5[:N - h][ok], up10[:N - h][ok], W[20][:N - h][ok]
        X = np.c_[np.ones(ok.sum()), u, u2]; res = lambda v: v - X @ np.linalg.lstsq(X, v, rcond=None)[0]  # noqa: E731
        part[f"{h}일 {nm}"] = dict(days=int(ok.sum()), **{q: round(float(np.corrcoef(res(w), res(y[ok]))[0, 1]), 3)
                                   for q, y in (("SOXX", ff[h].SOXX.to_numpy()), ("L-S", (ff[h]["L판"] - ff[h]["S판"]).to_numpy()))})
Q["partial_periods"] = part
Q["now"] = {d: dict(day=DAYS[DAYS.index(d) + 9], win20=round(float(w20[DAYS.index(d) + 9]), 2), win30=round(float(W[30][DAYS.index(d) + 9]), 3), Lwin20=round(float(WL[20][DAYS.index(d) + 9]), 2),
                    off_peak=round(float(C.SOXX.iloc[DAYS.index(d) + 9] / C.SOXX.iloc[DAYS.index(d):DAYS.index(d) + 10].max() - 1), 4)) for d in ("2026-07-30", "2026-09-11", "2026-12-11")}
Q["tie_day"] = [DAYS[i] for i in np.flatnonzero(np.nan_to_num(np.abs(old.win20.to_numpy() - w20)) > 1e-6)]
json.dump(Q, open(OUT / "results/verify/history2.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
for k, v in Q.items():
    print("##", k)
    for a in (v if isinstance(v, list) else v.items()):
        print("  ", a)
