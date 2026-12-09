"""이격매수매도 미러의 정규장 부분을 트레이딩뷰 계산 서버와 맞춰 본다 (2026-12-09).
서버 = mcp-tv-run-pine-indicator, AMEX:SOXL 5분 차트, 정규장만(서버 제약), sim3()을 그대로 옮긴 탐침 Pine이
request.security_lower_tf(…, "3")로 3분봉에서 돈 결과(매수 시각·매수가·매도 수익률, 5분 봉마다 마지막 3분봉 매수선).
미러 = eval_dip.sim3를 data.bars('SOXL', 3, 'reg')(정규장 3분봉만)에 돌린 것. 연장 3분봉 본 계산과는 EMA가 달라 값이 다르다.
"""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data, eval_dip as ev

# 서버 응답(2026-12-09 호출)에서 옮겨 적은 값
SERVER_BUYS = [(1795102380, 49.80708203632018), (1795185180, 40.175), (1795617000, 27.01), (1796653800, 33.78), (1796744520, 32.211954059090495)]
SERVER_SELL_RETS = [-0.14811311433463792, 0.11537025513378985, 0.04572380599777848, 0.01613380698638256]
SERVER_LVL = {1795029000: 46.968803304142305, 1795029300: 46.95730811384256, 1795102500: 49.826728885009004}   # 5분 봉 시작 → 그 안 마지막 3분봉 매수선
SERVER_FIRST_T = 1795029000


def main():
    b = data.bars("SOXL", 3, "reg")
    t = b.index
    em = np.asarray(t.hour * 60 + t.minute)
    kst = t.tz_convert("Asia/Seoul")
    t0 = kst.normalize() + pd.Timedelta(hours=ev.DEAD_HR)
    dead = np.where(kst >= t0, t0 + pd.Timedelta(days=1), t0)
    c = b["Close"].values.astype(float)
    d = dict(sym="SOXL", t=t, tns=t.as_unit("ns").asi8, kst=kst, dead=pd.DatetimeIndex(dead).as_unit("ns").asi8,
             o=b["Open"].values.astype(float), h=b["High"].values.astype(float), l=b["Low"].values.astype(float), c=c,
             ema=ev.ta_ema(c, ev.DEV_LEN), r=ev.ta_rsi(c, ev.RSI_LEN), reg=np.ones(len(c), bool), ses=np.zeros(len(c), int),
             etday=np.asarray(t.year * 10000 + t.month * 100 + t.day))
    tr, lvl, hot = ev.sim3(d)
    first = pd.Timestamp(SERVER_FIRST_T, unit="s", tz="UTC").tz_convert(data.ET)
    mine = [(int(d["tns"][x["ei"]] // 10**9), x["ent"], x["px"] / x["ent"] - 1, x["why"]) for x in tr if t[x["ei"]] >= first]
    rows = []
    for k in range(max(len(mine), len(SERVER_BUYS))):
        sv = SERVER_BUYS[k] if k < len(SERVER_BUYS) else (None, None)
        mn = mine[k] if k < len(mine) else (None, None, None, None)
        rows.append(dict(server_et=str(pd.Timestamp(sv[0], unit="s", tz="UTC").tz_convert(data.ET)) if sv[0] else None, server_ent=sv[1],
                         server_ret=SERVER_SELL_RETS[k] if k < len(SERVER_SELL_RETS) else None,
                         mirror_et=str(pd.Timestamp(mn[0], unit="s", tz="UTC").tz_convert(data.ET)) if mn[0] else None, mirror_ent=mn[1],
                         mirror_ret=mn[2] if mn[3] != "자료끝" else None))
    lv = []
    for ts, v in SERVER_LVL.items():
        a = pd.Timestamp(ts, unit="s", tz="UTC").tz_convert(data.ET)
        idx = np.where((t >= a) & (t < a + pd.Timedelta(minutes=5)))[0]
        lv.append(dict(t5=str(a), server=v, mirror=float(lvl[idx[-1]]) if len(idx) else None))
    out = dict(note=__doc__, buys=rows, lvl=lv,
               match_buy_time=all(r["server_et"] == r["mirror_et"] for r in rows),
               max_ent_diff=max(abs(r["server_ent"] - r["mirror_ent"]) / r["server_ent"] for r in rows if r["server_ent"] and r["mirror_ent"]),
               max_lvl_diff=max(abs(x["server"] - x["mirror"]) / x["server"] for x in lv if x["mirror"]))
    with open(os.path.join(data.OUT, "dip_tv_check.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=str)
    print(json.dumps(out, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
