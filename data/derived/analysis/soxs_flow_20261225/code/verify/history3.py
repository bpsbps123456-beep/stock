"""history 마무리: C1 재계산, SOXX 평균선 위 구간과 그 시작일 승률."""
import contextlib, io, json
with contextlib.redirect_stdout(io.StringIO()):
    from history import *  # noqa: F403
Z = {}
D = np.array(DAYS)
for n, a, b in (("7~9월", "2026-07-01", "2026-09-30"), ("10월", "2026-10-01", "2026-10-31"), ("11월", "2026-11-01", "2026-11-30"), ("12/1~15", "2026-12-01", "2026-12-15"), ("12/16~24", "2026-12-16", "2026-12-24")):
    for w, q in (("S", S), ("L", L)):
        y = q[(D[q.k] >= a) & (D[q.k] <= b)]
        Z[f"{w} {n}"] = [len(y), round(y.ok.mean() * 100, 1), round(y.ret.mean() * 100, 2)]
c = px.SOXX
Z["SMA 12/24"] = {n: round(float(c.rolling(n).mean().iloc[-1]), 2) for n in (5, 10, 20)} | {"SOXX": float(c.iloc[-1])}
up = (c >= c.rolling(20).mean()).loc[DAYS].to_numpy(); sp_ = []
for k in range(N):
    if up[k] and (k == 0 or not up[k - 1]):
        e = k
        while e + 1 < N and up[e + 1]: e += 1
        sp_.append(dict(first=DAYS[k], last=DAYS[e], days=e - k + 1, win20=None if np.isnan(w20[k]) else round(float(w20[k]), 2), S=round(cum(PS, k + 1, e + 1), 3), L=round(cum(PL, k + 1, e + 1), 3)))
Z["SMA20 위"] = sp_
# 승률이 낮은 날 다음 하루 SOXX·SOXL
nx = pd.DataFrame({s: C[s].shift(-1) / C[s] - 1 for s in T})
for t in (.4, .45):
    m = w20 <= t + 1e-9; v = np.isfinite(w20) & (np.arange(N) < N - 1)
    Z[f"다음날 20건<={t}"] = {s: [int((m & v).sum()), round(float(nx[s][m & v].mean()), 4), round(float(nx[s][~m & v].mean()), 4)] for s in T}
json.dump(Z, open(OUT / "results/verify/history3.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
for k, v in Z.items(): print(k, v)
