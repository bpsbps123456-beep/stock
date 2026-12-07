"""J1 필터의 s2 사건 단위 기여 순열 검정(engine 미사용). 같은 k=2 break kst 사건(s2) 중 무작위 n개 평균·순차 복리가 J1 이상일 확률.
결과: ../h2/verify3_repro_perm.json"""
import json
import numpy as np
import verify3_repro_stress as VS
import verify3_repro as V

sx, sxs = V.five("SOXX"), V.five("SOXS")
hs = V.half_spread("SOXS", sxs)
ev = V.j1_events(sx)
df = VS.trades2(ev, sxs, hs)              # 행 순서 = ev 중 체결된 사건(kst) — filt 열을 맞추려 다시 붙인다
keep = []
t = sxs["t"]
for e in ev.itertuples():
    j = int(np.searchsorted(t, e.t_sig, side="left"))
    if j >= len(t):
        continue
    if sxs["wall"][j] == 240 and j + 1 < len(t):
        j += 1
    if t[j] - e.t_sig > 15 * V.MIN or not (V.kst(e.t_sig) and V.kst(t[j])):
        continue
    keep.append(bool(e.filt))
df["filt"] = keep
s2 = df[(df.sd_entry >= V.sidx("2026-10-01")) & df.ret.notna()].reset_index(drop=True)
f = s2.filt.to_numpy()
obs_mean = s2.ret[f].mean()
rng = np.random.default_rng(7)
R, TE, TX = s2.ret.to_numpy(), s2.t_entry.to_numpy(), s2.t_exit.to_numpy()
def seqc(idx):
    idx = np.sort(idx); free = -1; r = []
    for i in idx[np.argsort(TE[idx], kind="stable")]:
        if TE[i] >= free:
            r.append(R[i]); free = TX[i]
    return np.prod(1 + np.array(r)) - 1
obs_seq = seqc(np.flatnonzero(f))
means, seqs = [], []
for _ in range(5000):
    idx = rng.choice(len(s2), f.sum(), replace=False)
    means.append(R[idx].mean()); seqs.append(seqc(idx))
res = dict(s2_events=int(len(s2)), filt_n=int(f.sum()), obs_mean=float(obs_mean), p_mean=float((np.array(means) >= obs_mean).mean()),
           obs_seq_s2=float(obs_seq), null_seq_median=float(np.median(seqs)), p_seq=float((np.array(seqs) >= obs_seq).mean()),
           tp_rate_filt=float((s2.how[f] == "tp").mean()), tp_rate_all=float((s2.how == "tp").mean()))
json.dump(res, open(V.ROOT / "h2" / "verify3_repro_perm.json", "w"), indent=1)
print(res)
