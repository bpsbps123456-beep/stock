import sys
from pathlib import Path
import numpy as np, pandas as pd
CODE = Path(r"C:\Users\geunt\OneDrive\Desktop\주식\data\derived\analysis\raw_rescan_20261211\cands\p2_soxs_min_code")
sys.path.insert(0, str(CODE))
import simulation as SIM
from rules import CANDIDATES
spec = CANDIDATES["soxs-minute-pullback-b50"]
R = SIM.Research()
raw = R.run(spec, spec["base"])
start = SIM.stamp("2026-07-01")
tr = SIM.choose(raw, start, SIM.END)
tr = tr.loc[tr.exit != SIM.PENDING].copy()
print("trades", len(tr), "cum", np.prod(1 + tr.ret) - 1)
# 원자료 feed·거래량
A = Path(r"C:\Users\geunt\OneDrive\Desktop\주식\data\derived\analysis")
d = pd.concat([pd.read_parquet(A / "soxs_minute_run_20261211/cache/m1_SOXS.parquet"),
               pd.read_parquet(A / "soxs_early_low_hold_20261211/cache/m1_SOXS_delta.parquet")]).sort_values("start")
d["ns"] = d["start"].dt.as_unit("ns").astype("int64")
d = d.drop_duplicates("ns", keep="first").set_index("ns")
def sess(ns):
    t = pd.Timestamp(int(ns), tz="UTC").tz_convert("America/New_York")
    hm = t.hour * 60 + t.minute
    if 570 <= hm < 960: return "reg"
    if 240 <= hm < 570: return "pre"
    if 960 <= hm < 1200: return "post"
    return "night"
rows = []
for r in tr.itertuples():
    e_ns = int(r.entry)
    x_ns = int(r.exit) - SIM.MIN if r.kind == 1 else int(r.exit)   # 목표 체결 봉 시작(청산 시각 = 봉+1분)
    eb = d.loc[e_ns] if e_ns in d.index else None
    xb = d.loc[x_ns] if x_ns in d.index else None
    rows.append(dict(entry_et=pd.Timestamp(e_ns, tz="UTC").tz_convert("America/New_York").strftime("%m-%d %H:%M"),
                     entry_sess=sess(e_ns), entry_feed=None if eb is None else eb["feed"], entry_vol=None if eb is None else eb["volume"],
                     kind=r.kind, ret=r.ret, exit_et=pd.Timestamp(x_ns, tz="UTC").tz_convert("America/New_York").strftime("%m-%d %H:%M"),
                     exit_sess=sess(x_ns), exit_feed=None if xb is None else xb["feed"], exit_vol=None if xb is None else xb["volume"],
                     exit_trades=None if xb is None else xb["trades"], hold_min=(int(r.exit) - e_ns) / 6e10))
T = pd.DataFrame(rows)
T.to_csv(Path(__file__).with_name("b50_trades.csv"), index=False)
print(T.groupby("entry_sess").agg(n=("ret", "size"), mean=("ret", "mean")).round(4))
print(T.groupby(["exit_sess", "kind"]).agg(n=("ret", "size"), mean=("ret", "mean")).round(4))
print("entry feed:", T.entry_feed.value_counts().to_dict(), " exit feed:", T.exit_feed.value_counts().to_dict())
tgt = T[T.kind == 1]
print("target-fill exit bar volume: median", tgt.exit_vol.median(), "p10", tgt.exit_vol.quantile(.1), "min", tgt.exit_vol.min(), "trades median", tgt.exit_trades.median(), "min", tgt.exit_trades.min())
print("hold minutes median", T.hold_min.median(), "share <60min", (T.hold_min < 60).mean().round(3))
# 정규장 봉만으로 진입·청산한 거래만 남기면?
reg_only = T[(T.entry_sess == "reg") & ((T.kind != 1) | (T.exit_sess == "reg"))]
print("reg-only entry&target trades:", len(reg_only), "cum", np.prod(1 + reg_only.ret) - 1)
# SIP만(야간 BOATS 체결 제외)
sip_only = T[(T.entry_feed == "sip") & ((T.kind != 1) | (T.exit_feed == "sip"))]
print("SIP-only entry&exit trades:", len(sip_only), "cum", np.prod(1 + sip_only.ret) - 1)
print(T.head(12).to_string())
